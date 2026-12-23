"""AI Video Kurgu Asistanı — Faz 2: referans düzeni ve güvenilir render."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import types

from gemini_support import GeminiError, friendly_error, parse_json_object, retry_call, uploaded_videos
from interview_layout_v2 import validate_style_profile as validate_profile, caption_prompt, map_captions, portrait_interview, scan_split_ranges
from edit_plan_support import validated_edit_plan
from video_engine import VideoError, check_tools, probe_video, render_video

st.set_page_config(page_title="AI Video Kurgu Asistanı", page_icon="🎬", layout="wide")

# Enable only on a private, single-user machine. Shared web apps otherwise
# isolate profiles in session state and allow JSON export/import.
STYLE_FILE = Path("learned_style_profile.json")
LOCAL_PROFILE = os.getenv("AI_VIDEO_LOCAL_PROFILE", "").lower() in {"1", "true", "yes"}
MIME_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime", ".m4v": "video/mp4", ".webm": "video/webm"}
MAX_REFERENCE_FILES = 10
MAX_TOTAL_REF_BYTES = 500 * 1024 * 1024


def load_saved_style():
    if LOCAL_PROFILE and STYLE_FILE.exists():
        try:
            return validate_profile(parse_json_object(STYLE_FILE.read_text(encoding="utf-8")))
        except (OSError, ValueError, GeminiError):
            st.warning("Yerel stil profili okunamadı. Geçerli bir JSON profili içe aktarabilirsiniz.")
    return None


def save_style(profile):
    if not LOCAL_PROFILE:
        return
    # Atomic replace prevents a partially written JSON file.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=STYLE_FILE.parent,
                                     prefix=".style-", delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(profile, handle, ensure_ascii=False, indent=2)
        except Exception:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(STYLE_FILE)
    finally:
        temp.unlink(missing_ok=True)


def get_client(api_key):
    return genai.Client(api_key=api_key.strip(), http_options=types.HttpOptions(timeout=120_000))


def generate_with_retry(client, model_name, contents):
    def on_retry(attempt, attempts, delay):
        st.toast(f"Gemini yoğun ({attempt}/{attempts}), {delay} sn sonra tekrar deneniyor.", icon="⏳")

    return retry_call(lambda: client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2),
    ), on_retry=on_retry)


def save_upload(upload, directory, name):
    suffix = Path(upload.name).suffix.lower()
    if suffix not in MIME_TYPES:
        raise VideoError("Desteklenmeyen video dosya uzantısı.")
    if not upload.size:
        raise VideoError("Video dosyası boş.")
    target = Path(directory) / (name + suffix)
    with target.open("wb") as handle:
        handle.write(upload.getbuffer())
    return target, MIME_TYPES[suffix]


def replace_profile(profile):
    validated = validate_profile(profile)
    # Session always retains the valid profile, even if optional disk storage fails.
    st.session_state.style_profile = validated
    try:
        save_style(validated)
    except OSError:
        st.warning("Profil oturumda hazır; yerel diske kaydedilemedi. JSON olarak indirin.")


def close_client(client):
    # The real SDK exposes close(); failure here must not hide an existing result.
    try:
        client.close()
    except Exception:
        pass


def extract_style_profile(client: genai.Client, model_name: str, uploaded_files: list, extra_notes: str) -> dict:
    prompt = f"""
Sen uzman bir video kurgu yönetmenisin. Sana verilen örnek/referans videoları izle, ses ritmini, kesim sıklığını,
sahne uzunluklarını, konuşma/boşluk yaklaşımını, enerji seviyesini ve kurgu kalıplarını analiz et.

Özellikle referansın görsel düzenini incele: iki konuşmacının üst üste yer aldığı 9:16 dikey röportaj ise layout=stacked_interview, başka bir düzen ise source yaz. Altyazı merkezdeyse center_captions=true, konuk üstteyse guest_on_top=true, sonunda ayrı kapanış kartı varsa outro_observed=true yaz. Gözlemlemediğin özelliği ekleme. 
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
  "default_command_bias": "Varsayılan kurgu yönelimi",
  "presentation": {{
    "layout": "source veya stacked_interview",
    "center_captions": true,
    "guest_on_top": true,
    "outro_observed": false
  }}
}}
"""
    response = generate_with_retry(client, model_name, [*uploaded_files, prompt])
    return validate_profile(parse_json_object(response.text))


def plan_edit_segments(
    client: genai.Client,
    model_name: str,
    uploaded_video,
    user_command: str,
    style_profile: dict | None,
    video_duration: float,
    portrait_mode: bool = False,
    split_ranges: list | None = None,
) -> dict:
    style_json = json.dumps(style_profile, ensure_ascii=False, indent=2) if style_profile else "Henüz kayıtlı stil profili yok."

    portrait_rules = ("Dikey röportaj modu: konuşmanın anlam bütünlüğünü koru, ayrı konuşmacıların cümlelerini "
                      "yarıda kesme. Mümkünse iki konuşmacının yan yana bulunduğu temiz çekimleri tercih et. "
                      "Kullanıcı aksini istemedikçe tanıtım jeneriklerini, reklam sahnelerini ve tekrarları çıkar. "
                      "Hız ve yakınlaştırma 1.0 olmalı; dikey kadraj ayrı motorla uygulanır. "
                      "Yazılı stil özetindeki tempo değerleri, konuşmayı rastgele bölmek için hedef değildir. "
                      "Ölçülen çift kamera aralıkları: " + json.dumps(split_ranges or []) +
                      ". Bunları tercih et, ancak anlamı korumak için gereken tek kamera sahnelerini tut."
                      if portrait_mode else "")
    prompt = f"""
Sen bir profesyonel video kurgu asistanısın. Ham videoyu baştan sona izle ve kullanıcının komutuna
ve (varsa) öğrenilmiş Stil Profiline göre hangi zaman aralıklarının korunacağını ve nasıl işleneceğini planla.

ÖĞRENİLMİŞ STİL PROFİLİ:
{style_json}

KULLANICI KOMUTU:
{user_command}
{portrait_rules}

Kurallar:
- Kaynak video süresi kesin olarak {video_duration:.6f} saniye (dakika değil). Her başlangıç ve bitiş bu sınır içinde olmalı.
- Zamanları yalnızca kaynağın başından itibaren toplam saniye olarak hesapla. Örneğin 15:53, 953 saniyedir; 1553 saniye değildir.
- En kısa bölüm 0,1 saniye; en fazla 300 bölüm.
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
    plan = validated_edit_plan(
        lambda request: generate_with_retry(client, model_name, [uploaded_video, request]).text,
        prompt, video_duration, on_notice=st.warning,
    )
    if portrait_mode:
        for segment in plan["segments"]:
            segment["speed"] = 1.0
            segment["zoom_factor"] = 1.0
    return plan



st.title("🎬 Yapay Zeka Video Kurgu Asistanı")
st.caption("Referans videolardan stil öğrenin, ham videonuzu komutla kurgulayın.")

if "style_profile" not in st.session_state:
    st.session_state.style_profile = load_saved_style()
if "edit_result" not in st.session_state:
    st.session_state.edit_result = None
if "saved_plan" not in st.session_state:
    st.session_state.saved_plan = None

with st.sidebar:
    st.header("⚙️ Ayarlar")
    env_key = os.getenv("GEMINI_API_KEY", "")
    if env_key:
        st.caption("Sunucu API anahtarı ayarlanmış; isterseniz kendi anahtarınızı kullanın.")
    manual_key = st.text_input("Gemini API Anahtarı", type="password", placeholder="AIza...",
                               help="Anahtar kodda saklanmaz. Google AI Studio'dan alın.")
    api_key = manual_key.strip() or env_key.strip()
    preset = st.selectbox("Gemini Modeli", ["gemini-3.5-flash-lite", "gemini-3.8-flash", "Özel model adı gir..."])
    model_name = st.text_input("Özel model adı", value="gemini-3.5-flash-lite").strip() if preset == "Özel model adı gir..." else preset

    if st.button("API bağlantısını test et", use_container_width=True):
        if not api_key or not model_name:
            st.error("Önce API anahtarını ve model adını girin.")
        else:
            try:
                client = get_client(api_key)
                try:
                    with st.spinner("Model erişimi kontrol ediliyor..."):
                        # Metadata request only; no generated text or uploaded video.
                        result = client.models.get(model=model_name)
                    st.success(f"Model bilgisine erişildi: {getattr(result, 'name', model_name)}")
                    st.caption("Video üretim kotası, gerçek bir analiz isteğinde doğrulanır.")
                finally:
                    close_client(client)
            except Exception as exc:
                st.error(friendly_error(exc))
    try:
        check_tools()
        st.success("FFmpeg ve FFprobe hazır")
        tools_ready = True
    except VideoError as exc:
        st.error(str(exc))
        tools_ready = False

    st.divider()
    st.subheader("📌 Kayıtlı stil")
    profile = st.session_state.style_profile
    if profile:
        st.success(profile["style_name"])
        st.download_button("Stil profilini indir", json.dumps(profile, ensure_ascii=False, indent=2),
                           file_name="learned_style_profile.json", mime="application/json", use_container_width=True)
        if st.button("Stil profilini sil", use_container_width=True):
            if LOCAL_PROFILE:
                try:
                    STYLE_FILE.unlink(missing_ok=True)
                except OSError:
                    st.error("Yerel profil silinemedi.")
                    st.stop()
            st.session_state.style_profile = None
            st.rerun()
    else:
        st.info("Henüz stil profili yok.")
    if not LOCAL_PROFILE:
        st.caption("Profil bu oturuma özeldir. Sonraki oturum için JSON olarak indirin.")
    imported = st.file_uploader("Kayıtlı stili içe aktar", type=["json"], key="style_import")
    if st.button("Profili yükle", disabled=imported is None):
        try:
            if imported.size > 1024 * 1024:
                raise GeminiError("Stil profili 1 MB'dan küçük olmalı.")
            replace_profile(parse_json_object(imported.getvalue().decode("utf-8")))
            st.rerun()
        except (UnicodeDecodeError, GeminiError) as exc:
            st.error(str(exc))

tab1, tab2 = st.tabs(["1️⃣ Stil Öğrenme (Referans Video)", "2️⃣ Otomatik Kurgu (Ham Video)"])

with tab1:
    st.subheader("Örnek videolardan kurgu stili öğren")
    refs = st.file_uploader("Referans videoları seçin", type=["mp4", "mov", "m4v", "webm"],
                            accept_multiple_files=True, key="ref_uploader")
    notes = st.text_area("Ek stil notları (opsiyonel)",
                         placeholder="Örn. Hızlı kesmeler, kısa duraksamalar, enerjik tempo.")
    st.caption("Analiz başlatıldığında seçili videolar Google Gemini API'ye gönderilir.")
    if st.button("🧠 Videoları izle ve stil çıkar", type="primary", use_container_width=True):
        if not api_key or not model_name:
            st.error("Gemini API anahtarı ve model gerekli.")
        elif not tools_ready:
            st.error("FFmpeg kurulumu gerekli.")
        elif not refs:
            st.error("En az bir referans video seçin.")
        elif len(refs) > MAX_REFERENCE_FILES or sum(f.size for f in refs) > MAX_TOTAL_REF_BYTES:
            st.error("En fazla 10 referans video ve toplam 500 MB yükleyin.")
        else:
            try:
                with st.spinner("Videolar doğrulanıyor ve Gemini tarafından analiz ediliyor..."):
                    with tempfile.TemporaryDirectory(prefix="reference-") as directory:
                        paths = [save_upload(f, directory, f"ref_{i}") for i, f in enumerate(refs)]
                        for path, _ in paths:
                            probe_video(path)
                        client = get_client(api_key)
                        try:
                            with uploaded_videos(client, paths, st.warning) as uploaded:
                                profile = extract_style_profile(client, model_name, uploaded, notes)
                            replace_profile(profile)
                        finally:
                            close_client(client)
                st.success("Stil profili çıkarıldı. Sol menüden indirebilirsiniz.")
                st.rerun()
            except VideoError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(friendly_error(exc))
    if st.session_state.style_profile:
        st.subheader("Öğrenilen stil profili")
        st.json(st.session_state.style_profile)

with tab2:
    st.subheader("Ham videoyu komutla kurgula")
    raw_file = st.file_uploader("Ham video seçin", type=["mp4", "mov", "m4v", "webm"], key="raw_uploader")
    raw_id = hashlib.sha256(raw_file.getbuffer()).hexdigest() if raw_file else None
    if raw_file:
        st.video(raw_file)
    if st.session_state.saved_plan and st.session_state.saved_plan["source"] != raw_id:
        st.session_state.saved_plan = None
    if st.session_state.edit_result and st.session_state.edit_result["source"] != raw_id:
        st.session_state.edit_result = None

    profile = st.session_state.style_profile
    if profile and st.button("Stil profilinin önerdiği komutu kullan"):
        st.session_state.command_text = profile["default_command_bias"]
    command = st.text_area("Kurgu komutunuz", key="command_text", height=100,
                           placeholder="Örn. Boş kısımları kes, dikkat çekici anları tut.")
    use_style = st.checkbox("Öğrenilen stil profilini uygula", value=bool(profile), disabled=not bool(profile))
    presentation = profile.get("presentation", {}) if profile and use_style else {}
    format_choice = st.selectbox("Çıktı düzeni", ["Öğrenilen düzen", "9:16 – İki konuşmacı üst üste", "Kaynak görüntü oranı"])
    portrait_mode = (format_choice == "9:16 – İki konuşmacı üst üste" or
                     (format_choice == "Öğrenilen düzen" and presentation.get("layout") == "stacked_interview"))
    if format_choice == "Öğrenilen düzen" and use_style and not presentation:
        st.info("Bu eski stil profilinde görsel düzen kayıtlı değil. Referansı yeniden analiz edin veya 9:16 düzenini elle seçin.")
    if portrait_mode:
        st.caption("Desteklenen yan yana TV düzeninde sağ ve sol görüntü ayrı ayrı kırpılır. Tanınmayan veya tek kamera sahneleri güvenli biçimde tam görüntü olarak yer alır.")
        guest_top = st.checkbox("Sağdaki konuşmacı üstte", value=presentation.get("guest_on_top", True))
        captions_enabled = st.checkbox("Ortada Türkçe konuşma altyazıları", value=presentation.get("center_captions", True),
                                       help="Gemini bir ek yazıya dökme isteği yapar. Zamanlamalar tahminidir.")
        if presentation.get("outro_observed"):
            st.caption("Referansta kapanış kartı tespit edildi. Kapanış görseli henüz otomatik eklenmez.")
    else:
        guest_top, captions_enabled = True, False
    st.caption("Plan için ham video Gemini API'ye gönderilir; render FFmpeg ile yapılır. Geçersiz plan için en fazla bir ek istek yapılabilir.")

    def render_saved():
        progress = st.progress(0.0, text="Video işleniyor...")
        try:
            with tempfile.TemporaryDirectory(prefix="render-") as directory:
                source, _ = save_upload(raw_file, directory, "source")
                output = Path(directory) / "edited.mp4"
                saved = st.session_state.saved_plan
                portrait = saved.get("portrait", False)
                base_output = Path(directory) / "base.mp4" if portrait else output
                info = render_video(source, base_output, saved["plan"],
                                    progress=lambda value, note: progress.progress(value * (.6 if portrait else 1), text=note))
                split_seconds = None
                if portrait:
                    info, split_seconds = portrait_interview(base_output, output, saved.get("captions", []),
                        saved.get("guest_top", True), progress=lambda note: progress.progress(.7, text=note))
                st.session_state.edit_result = {"source": raw_id, "bytes": output.read_bytes(), "duration": info.duration,
                                                "size": f"{info.width} × {info.height}", "audio": info.has_audio,
                                                "split_seconds": split_seconds,
                                                "caption_count": len(saved.get("captions", []))}
        finally:
            progress.empty()

    def create_plan():
        with tempfile.TemporaryDirectory(prefix="analysis-") as directory:
            path, mime = save_upload(raw_file, directory, "source")
            info = probe_video(path)
            ranges = []
            if portrait_mode and info.width > info.height:
                ranges = scan_split_ranges(path, info.duration)
                if not ranges:
                    st.warning("Desteklenen çift kamera çerçevesi ham videoda tespit edilmedi.")
            client = get_client(api_key)
            try:
                with uploaded_videos(client, [(path, mime)], st.warning) as uploaded:
                    plan = plan_edit_segments(client, model_name, uploaded[0], command.strip(),
                                              profile if use_style else None, info.duration, portrait_mode, ranges)
                    captions = []
                    if captions_enabled:
                        try:
                            response = generate_with_retry(client, model_name, [uploaded[0], caption_prompt(plan, info.duration)])
                            captions = map_captions(response.text, plan, info.duration)
                            if not captions:
                                st.warning("Geçerli altyazı bulunamadı; kurgu altyazısız oluşturulabilir.")
                        except Exception:
                            st.warning("Altyazı analizi tamamlanamadı; video altyazısız oluşturulabilir.")
                    return plan, captions
            finally:
                close_client(client)

    left, right = st.columns(2)
    automatic = left.button("✂️ Planla ve kurgula", type="primary", use_container_width=True)
    just_plan = right.button("Yalnızca plan oluştur", use_container_width=True)
    if automatic or just_plan:
        if not api_key or not model_name:
            st.error("Gemini API anahtarı ve model gerekli.")
        elif not tools_ready:
            st.error("FFmpeg kurulumu gerekli.")
        elif not raw_file or not command.strip():
            st.error("Bir video seçin ve kurgu komutu yazın.")
        else:
            try:
                with st.spinner("1/2: Video analiz ediliyor..."):
                    plan, captions = create_plan()
                st.session_state.saved_plan = {"source": raw_id, "plan": plan, "portrait": portrait_mode,
                                               "guest_top": guest_top, "captions": captions}
                st.session_state.edit_result = None
                if automatic:
                    render_saved()
            except VideoError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(friendly_error(exc))

    if st.session_state.saved_plan:
        plan = st.session_state.saved_plan["plan"]
        st.info(plan["edit_summary"] or "Kurgu planı hazır.")
        if st.session_state.saved_plan.get("portrait"):
            st.caption(f"Kayıtlı plan: 9:16 · {len(st.session_state.saved_plan.get('captions', []))} altyazı")
        with st.expander("Seçilen zaman aralıkları", expanded=False):
            st.json(plan["segments"])
        st.download_button("Kurgu planını indir", json.dumps(plan, ensure_ascii=False, indent=2),
                           "edit_plan.json", "application/json")
        if st.button("Mevcut planı render et (API kullanmadan)", disabled=not tools_ready, use_container_width=True):
            try:
                render_saved()
            except VideoError as exc:
                st.error(str(exc))
            except OSError:
                st.error("Video oluşturulurken dosya veya disk hatası oluştu.")

    result = st.session_state.edit_result
    if result:
        st.success(f"Video hazır · {result['duration']:.2f} sn · {result['size']} · " +
                   ("Sesli" if result["audio"] else "Sessiz kaynak"))
        if result.get("split_seconds") is not None:
            st.info(f"Çift ekran düzeni uygulanan süre: {result['split_seconds']:.1f} sn / {result['duration']:.1f} sn · {result.get('caption_count', 0)} altyazı")
            if result["split_seconds"] < 1:
                st.warning("Desteklenen yan yana TV düzeni tespit edilmedi; görüntü yanlış kırpılmadan dikey tuvale yerleştirildi.")
        st.video(result["bytes"], format="video/mp4")
        st.download_button("⬇️ Kurgulanmış videoyu indir", result["bytes"], file_name="kurgulanmis_video.mp4",
                           mime="video/mp4", use_container_width=True)
