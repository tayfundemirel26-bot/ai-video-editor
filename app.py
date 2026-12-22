import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(
    page_title="AI Video Kurgu Asistanı",
    page_icon="🎬",
    layout="wide",
)

STYLE_FILE = Path("learned_style_profile.json")


def load_saved_style() -> dict | None:
    if STYLE_FILE.exists():
        try:
            return json.loads(STYLE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def save_style(profile: dict) -> None:
    STYLE_FILE.write_text(
        json.dumps(profile, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key.strip())


def parse_json_safely(raw_text: str) -> dict:
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def generate_with_retry(
    client: genai.Client,
    model_name: str,
    contents: list,
    max_retries: int = 4,
):
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
        except Exception as e:
            last_err = e
            err_str = str(e)
            is_transient = ("503" in err_str) or ("UNAVAILABLE" in err_str) or ("429" in err_str) or ("RESOURCE_EXHAUSTED" in err_str)
            if not is_transient or attempt == max_retries:
                raise
            wait_sec = attempt * 4
            st.toast(f"Sunucu yoğun ({attempt}/{max_retries}), {wait_sec} sn sonra tekrar deneniyor...", icon="⏳")
            time.sleep(wait_sec)
    raise last_err


def upload_and_wait_video(client: genai.Client, video_bytes: bytes, mime_type: str, suffix: str):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    try:
        uploaded = client.files.upload(file=tmp_path, config={"mime_type": mime_type or "video/mp4"})
        while getattr(uploaded, "state", None) and str(uploaded.state).upper().endswith("PROCESSING"):
            time.sleep(2)
            uploaded = client.files.get(name=uploaded.name)
        return uploaded
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def extract_style_profile(client: genai.Client, model_name: str, uploaded_files: list, extra_notes: str) -> dict:
    prompt = f"""
Sen uzman bir video kurgu yönetmenisin. Sana verilen örnek/referans videoları izle, ses ritmini, kesim sıklığını,
sahne uzunluklarını, konuşma/boşluk yaklaşımını, enerji seviyesini ve kurgu kalıplarını analiz et.

Ek kullanıcı notu: {extra_notes or "Belirtilmedi"}

Yanıtını YALNIZCA geçerli bir JSON nesnesi olarak ver.
Şu alanları içersin:
{{
  "style_name": "Kısa stil adı",
  "pacing_summary": "Kesim hızı ve ritim özeti",
  "target_clip_duration_sec": 3.5,
  "silence_handling": "Sessiz/duraksama kısımlarına yaklaşım",
  "energy_and_tone": "Genel enerji ve anlatım tonu",
  "editing_rules": ["Kural 1", "Kural 2", "Kural 3"],
  "default_command_bias": "Varsayılan kurgu yönelimi"
}}
"""
    response = generate_with_retry(client, model_name, [*uploaded_files, prompt])
    return parse_json_safely(response.text)


def plan_edit_segments(
    client: genai.Client,
    model_name: str,
    uploaded_video,
    user_command: str,
    style_profile: dict | None,
) -> dict:
    style_json = json.dumps(style_profile, ensure_ascii=False, indent=2) if style_profile else "Henüz kayıtlı stil profili yok."

    prompt = f"""
Sen bir profesyonel video kurgu asistanısın. Ham videoyu baştan sona izle ve kullanıcının komutuna
ve (varsa) öğrenilmiş Stil Profiline göre hangi zaman aralıklarının korunacağını ve nasıl işleneceğini planla.

ÖĞRENİLMİŞ STİL PROFİLİ:
{style_json}

KULLANICI KOMUTU:
{user_command}

Kurallar:
- Zamanları saniye cinsinden (ondalıklı olabilir, örn. 1.5, 12.8) ver.
- "start" her zaman "end" değerinden küçük olmalı ve 0 veya pozitif olmalı.
- "speed" değeri 0.75 ile 2.0 arasında olsun (normal hız 1.0).
- "zoom_factor" değeri 1.0 ile 1.25 arasında olsun (1.0 = zoom yok).
- Sıkıcı, boş veya komutla uyumsuz kısımları segments listesine dahil etme.

Yanıtını YALNIZCA geçerli bir JSON nesnesi olarak ver:
{{
  "edit_summary": "Yapılan kurgu kararlarının kısa Türkçe özeti",
  "segments": [
    {{
      "start": 0.0,
      "end": 5.5,
      "speed": 1.0,
      "zoom_factor": 1.0,
      "reason": "Bu bölüm neden seçildi"
    }}
  ]
}}
"""
    response = generate_with_retry(client, model_name, [uploaded_video, prompt])
    return parse_json_safely(response.text)


def render_with_ffmpeg(input_video_bytes: bytes, suffix: str, segments: list[dict]) -> tuple[bytes | None, str | None]:
    if not segments:
        return None, "En az bir geçerli kesim aralığı (segment) seçilemedi."

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, f"input{suffix}")
        with open(in_path, "wb") as f:
            f.write(input_video_bytes)

        part_paths = []
        for idx, seg in enumerate(segments):
            start = max(0.0, float(seg.get("start", 0.0)))
            end = float(seg.get("end", 0.0))
            if end <= start:
                continue

            duration = end - start
            speed = float(seg.get("speed", 1.0))
            speed = max(0.75, min(2.0, speed))
            zoom = float(seg.get("zoom_factor", 1.0))
            zoom = max(1.0, min(1.25, zoom))

            part_out = os.path.join(tmpdir, f"part_{idx}.mp4")

            vf_filters = []
            if zoom > 1.0:
                vf_filters.append(f"crop=iw/{zoom}:ih/{zoom},scale=trunc(iw/2)*2:trunc(ih/2)*2")
            else:
                vf_filters.append("scale=trunc(iw/2)*2:trunc(ih/2)*2")

            if abs(speed - 1.0) > 0.01:
                vf_filters.append(f"setpts={1.0 / speed}*PTS")

            vf_chain = ",".join(vf_filters)
            af_chain = f"atempo={speed:.2f}" if abs(speed - 1.0) > 0.01 else "anull"

            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{duration:.3f}",
                "-i",
                in_path,
                "-vf",
                vf_chain,
                "-af",
                af_chain,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                part_out,
            ]

            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                cmd_no_audio = [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{start:.3f}",
                    "-t",
                    f"{duration:.3f}",
                    "-i",
                    in_path,
                    "-vf",
                    vf_chain,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "23",
                    "-an",
                    part_out,
                ]
                proc2 = subprocess.run(cmd_no_audio, capture_output=True, text=True)
                if proc2.returncode != 0:
                    return None, f"Parça {idx + 1} işlenemedi: {proc2.stderr[-400:]}"

            if os.path.exists(part_out) and os.path.getsize(part_out) > 0:
                part_paths.append(part_out)

        if not part_paths:
            return None, "Hiçbir video parçası oluşturulamadı. Zaman aralıklarını kontrol edin."

        concat_list = os.path.join(tmpdir, "concat.txt")
        with open(concat_list, "w", encoding="utf-8") as f:
            for p in part_paths:
                f.write(f"file '{p}'\n")

        final_out = os.path.join(tmpdir, "final_edited.mp4")
        concat_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_list,
            "-c",
            "copy",
            final_out,
        ]
        c_proc = subprocess.run(concat_cmd, capture_output=True, text=True)
        if c_proc.returncode != 0:
            concat_reenc = [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                concat_list,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-c:a",
                "aac",
                final_out,
            ]
            c_proc2 = subprocess.run(concat_reenc, capture_output=True, text=True)
            if c_proc2.returncode != 0:
                return None, f"Birleştirme hatası: {c_proc2.stderr[-400:]}"

        with open(final_out, "rb") as f:
            return f.read(), None


# --- ARAYÜZ ---
st.title("🎬 Yapay Zeka Video Kurgu Asistanı")
st.caption("Örnek videoları izleyerek stil öğrenir, komutlarınıza göre FFmpeg ile kurgular.")

if "style_profile" not in st.session_state:
    st.session_state.style_profile = load_saved_style()

with st.sidebar:
    st.header("⚙️ Ayarlar")
    env_key = os.getenv("GEMINI_API_KEY", "")
    api_key = st.text_input(
        "Gemini API Anahtarı",
        value=env_key,
        type="password",
        placeholder="AIza...",
        help="Google AI Studio'dan aldığınız API anahtarını girin.",
    )
    selected_preset = st.selectbox(
        "Hazır Gemini Modeli",
        options=["gemini-3.5-flash-lite", "gemini-3.8-flash", "Özel model adı gir..."],
        index=0,
    )
    if selected_preset == "Özel model adı gir...":
        model_name = st.text_input(
            "Özel Model Adı",
            value="gemini-3.5-flash-lite",
            placeholder="örn. gemini-3.5-flash-lite",
        ).strip() or "gemini-3.5-flash-lite"
    else:
        model_name = selected_preset

    st.divider()
    st.subheader("📌 Kayıtlı Stil Durumu")
    if st.session_state.style_profile:
        st.success(f"Aktif Stil: {st.session_state.style_profile.get('style_name', 'Özel Stil')}")
        if st.button("Stil Profilini Sil", use_container_width=True):
            st.session_state.style_profile = None
            if STYLE_FILE.exists():
                STYLE_FILE.unlink()
            st.rerun()
    else:
        st.info("Henüz stil profili öğrenilmedi.")

tab1, tab2 = st.tabs(["1️⃣ Stil Öğrenme (Referans Video)", "2️⃣ Otomatik Kurgu (Ham Video)"])

with tab1:
    st.subheader("Örnek Videolardan Kurgu Stili Öğren")
    st.write("Beğendiğiniz, daha önce kurgulanmış 1 veya birden fazla kısa video yükleyin. Yapay zeka izleyip tarzınızı çıkarsın.")

    ref_files = st.file_uploader(
        "Referans Videoları Seçin",
        type=["mp4", "mov", "m4v", "webm"],
        accept_multiple_files=True,
        key="ref_uploader",
    )
    ref_notes = st.text_area(
        "Ek Stil Notları (Opsiyonel)",
        placeholder="Örn: Konuşma aralarındaki duraksamaları sevmiyorum, hızlı kesimler ve enerjik tempo istiyorum.",
    )

    if st.button("🧠 Videoları İzle ve Stil Çıkar", type="primary", use_container_width=True):
        if not api_key:
            st.error("Lütfen sol menüden Gemini API Anahtarınızı girin.")
        elif not ref_files:
            st.error("Lütfen en az bir referans video yükleyin.")
        else:
            with st.spinner("Referans videolar yükleniyor ve yapay zeka tarafından izleniyor..."):
                try:
                    client = get_client(api_key)
                    uploaded_refs = []
                    for rf in ref_files:
                        suffix = Path(rf.name).suffix or ".mp4"
                        u_file = upload_and_wait_video(client, rf.getvalue(), rf.type or "video/mp4", suffix)
                        uploaded_refs.append(u_file)

                    profile = extract_style_profile(client, model_name, uploaded_refs, ref_notes)
                    st.session_state.style_profile = profile
                    save_style(profile)
                    st.success("Stil profili çıkarıldı ve kaydedildi!")
                except Exception as e:
                    st.error(f"Stil analizi sırasında hata oluştu: {e}")

    if st.session_state.style_profile:
        st.divider()
        st.markdown("### 📋 Öğrenilen Stil Profili")
        st.json(st.session_state.style_profile)

with tab2:
    st.subheader("Ham Videoyu Komutla Kurgula")
    raw_file = st.file_uploader(
        "Kurgulanacak Ham Videoyu Yükleyin",
        type=["mp4", "mov", "m4v", "webm"],
        key="raw_uploader",
    )

    if raw_file:
        st.video(raw_file)

    default_cmd = ""
    if st.session_state.style_profile and st.session_state.style_profile.get("default_command_bias"):
        default_cmd = st.session_state.style_profile["default_command_bias"]

    command_text = st.text_area(
        "Kurgu Komutunuz",
        value=default_cmd,
        placeholder="Örn: Boş ve sessiz kısımları kes, en dikkat çekici anları tut, akıcı bir kısa video yap.",
        height=100,
    )

    use_style = st.checkbox(
        "Öğrenilen Stil Profilini uygula",
        value=bool(st.session_state.style_profile),
        disabled=not bool(st.session_state.style_profile),
    )

    if st.button("✂️ Yapay Zeka ile Kurgula", type="primary", use_container_width=True):
        if not api_key:
            st.error("Lütfen sol menüden Gemini API Anahtarınızı girin.")
        elif not raw_file:
            st.error("Lütfen önce bir ham video yükleyin.")
        elif not command_text.strip():
            st.error("Lütfen bir kurgu komutu yazın.")
        else:
            active_style = st.session_state.style_profile if use_style else None
            suffix = Path(raw_file.name).suffix or ".mp4"
            raw_bytes = raw_file.getvalue()

            with st.spinner("1/2: Yapay zeka videoyu izliyor ve kesim planı çıkarıyor..."):
                try:
                    client = get_client(api_key)
                    uploaded_raw = upload_and_wait_video(client, raw_bytes, raw_file.type or "video/mp4", suffix)
                    plan = plan_edit_segments(client, model_name, uploaded_raw, command_text.strip(), active_style)
                except Exception as e:
                    st.error(f"Kurgu planı oluşturulurken hata: {e}")
                    st.stop()

            st.info(f"**Kurgu Özeti:** {plan.get('edit_summary', '')}")
            segments = plan.get("segments", [])
            if segments:
                with st.expander("📐 Seçilen Zaman Aralıkları (Plan)", expanded=False):
                    st.json(segments)

            with st.spinner("2/2: FFmpeg kesim ve birleştirme işlemini yapıyor..."):
                out_bytes, err = render_with_ffmpeg(raw_bytes, suffix, segments)

            if err:
                st.error(err)
            elif out_bytes:
                st.success("Video başarıyla kurgulandı!")
                st.video(out_bytes)
                st.download_button(
                    label="⬇️ Kurgulanmış Videoyu İndir (.mp4)",
                    data=out_bytes,
                    file_name="kurgulanmis_video.mp4",
                    mime="video/mp4",
                    use_container_width=True,
                )
