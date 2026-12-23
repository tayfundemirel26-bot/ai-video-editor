"""Gemini file lifecycle and response validation, independent of Streamlit."""
from __future__ import annotations

import json
import math
import re
import time
from contextlib import contextmanager
from pathlib import Path


class GeminiError(RuntimeError):
    pass


def parse_json_object(raw: str) -> dict:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise GeminiError("Gemini geçerli JSON planı döndürmedi. Komutu kısaltıp tekrar deneyin.") from exc
    if not isinstance(value, dict):
        raise GeminiError("Gemini yanıtı JSON nesnesi olmalı.")
    return value


def validate_profile(profile: dict) -> dict:
    if not isinstance(profile, dict):
        raise GeminiError("Stil profili nesne olmalı.")
    keys = ("style_name", "pacing_summary", "silence_handling", "energy_and_tone", "default_command_bias")
    for key in keys:
        if not isinstance(profile.get(key), str) or not profile[key].strip():
            raise GeminiError(f"Stil profilinde geçersiz veya eksik alan: {key}")
    duration = profile.get("target_clip_duration_sec")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not (0 < duration <= 3600):
        raise GeminiError("Hedef klip süresi geçersiz.")
    if not math.isfinite(float(duration)):
        raise GeminiError("Hedef klip süresi sonlu olmalı.")
    rules = profile.get("editing_rules")
    if not isinstance(rules, list) or not rules or any(not isinstance(r, str) or not r.strip() for r in rules):
        raise GeminiError("Stil profilindeki kurallar geçersiz.")
    return {key: profile[key] for key in (*keys, "target_clip_duration_sec", "editing_rules")}


def error_code(exc):
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    try:
        return int(code)
    except (ValueError, TypeError):
        status = getattr(exc, "status", "")
        return {"RESOURCE_EXHAUSTED": 429, "UNAVAILABLE": 503, "PERMISSION_DENIED": 403, "NOT_FOUND": 404,
                "INVALID_ARGUMENT": 400, "UNAUTHENTICATED": 401, "DEADLINE_EXCEEDED": 504}.get(str(status))


def friendly_error(exc):
    if isinstance(exc, GeminiError):
        return str(exc)
    code = error_code(exc)
    messages = {
        400: "Gemini isteği geçersiz. Modelin video desteğini ve dosya biçimini kontrol edin.",
        401: "Gemini API anahtarı geçersiz.",
        403: "API anahtarının seçilen modele erişimi yok.",
        404: "Seçilen Gemini modeli veya yüklenen dosya bulunamadı. Modeli değiştirin.",
        413: "Video dosyası API için çok büyük.",
        429: "Gemini kullanım kotası veya istek hızı sınırı aşıldı. Kota bilgilerini kontrol edin.",
        500: "Gemini sunucu hatası. Daha sonra yeniden deneyin.",
        502: "Gemini sunucusu geçici olarak erişilemiyor.",
        503: "Gemini sunucusu yoğun veya geçici olarak erişilemiyor.",
        504: "Gemini zaman aşımına uğradı.",
    }
    return messages.get(code, f"Gemini bağlantı/işleme hatası ({type(exc).__name__}). API bağlantısını kontrol edin.")


def retry_call(action, on_retry=None, attempts=4, sleep=time.sleep):
    for index in range(attempts):
        try:
            return action()
        except Exception as exc:
            # Do not repeatedly send quota-exhausted requests; user must check their limit.
            if error_code(exc) not in (500, 502, 503, 504) or index == attempts - 1:
                raise
            delay = 2 ** (index + 1)
            if on_retry:
                on_retry(index + 1, attempts, delay)
            sleep(delay)


def _state(upload):
    value = getattr(upload, "state", None)
    return str(getattr(value, "name", value)).upper().split(".")[-1]


def wait_file(client, uploaded, timeout=180, sleep=time.sleep, clock=time.monotonic):
    deadline = clock() + timeout
    while True:
        state = _state(uploaded)
        if state == "ACTIVE":
            return uploaded
        if state != "PROCESSING":
            raise GeminiError(f"Gemini video işleme başarısız veya desteklenmeyen durum: {state}")
        remaining = deadline - clock()
        if remaining <= 0:
            raise GeminiError("Gemini videoyu zamanında hazırlayamadı. Daha kısa bir dosyayla deneyin.")
        sleep(min(2, remaining))
        if clock() >= deadline:
            raise GeminiError("Gemini videoyu zamanında hazırlayamadı. Daha kısa bir dosyayla deneyin.")
        uploaded = client.files.get(name=uploaded.name)


@contextmanager
def uploaded_videos(client, paths, on_cleanup_error=None):
    """Delete every remotely uploaded file, including partially failed batches."""
    names = []
    try:
        ready = []
        for path, mime in paths:
            upload = client.files.upload(file=str(Path(path)), config={"mime_type": mime})
            if getattr(upload, "name", None):
                names.append(upload.name)
            ready.append(wait_file(client, upload))
        yield ready
    finally:
        for name in names:
            try:
                client.files.delete(name=name)
            except Exception:
                if on_cleanup_error:
                    on_cleanup_error("Gemini geçici dosyası silinemedi. Google AI Studio dosyalarını kontrol edin.")


def validated_edit_plan(generate, prompt, video_duration, on_notice=None):
    """Validate Gemini's plan, correct at most one second of end rounding,
    and request at most one fresh plan if any substantive error remains.

    generate receives the prompt; the caller retains the same uploaded video.
    API errors propagate without a second plan request.
    """
    from video_engine import VideoError, validate_plan

    def check(raw):
        plan = parse_json_object(raw)
        segments = plan.get("segments")
        adjusted = []
        if isinstance(segments, list):
            for index, segment in enumerate(segments, 1):
                if not isinstance(segment, dict):
                    continue
                start, end = segment.get("start"), segment.get("end")
                if (type(start) in (int, float) and type(end) in (int, float)
                        and 0 <= start < video_duration
                        and video_duration < end <= video_duration + 1
                        and video_duration - start >= 0.1):
                    segment["end"] = video_duration
                    adjusted.append(index)
        valid = validate_plan(plan, video_duration)
        if adjusted and on_notice:
            on_notice("Video sonuna taşan en fazla 1 saniyelik zaman yuvarlaması düzeltildi: "
                      + ", ".join(str(i) for i in adjusted) + ".")
        return valid

    raw = generate(prompt)
    try:
        return check(raw)
    except (GeminiError, VideoError) as first_error:
        if on_notice:
            on_notice("İlk kurgu planı geçersiz. Aynı video için bir kez düzeltilmiş plan isteniyor.")
        # Treat the prior model output as data, not as instructions. Include only
        # a bounded excerpt, keeping the full original task and source video.
        previous = json.dumps((raw or "")[:40_000], ensure_ascii=False)
        correction = (
            f"{prompt}\n\nÖNCEKİ PLANIN DOĞRULAMA HATASI: {first_error}\n"
            f"Kaynak süre kesin olarak {video_duration:.6f} saniyedir. "
            "İlk planın geçerli kararlarını ve kullanıcının kurgu amacını koru. "
            "Her bölümün başlangıç ve bitişini videoya bakarak yeniden doğrula. "
            "Negatif, ters, sıfır süreli veya kaynak dışında zaman aralığı verme. "
            "Dakika:saniye kodlarını saniyeye doğru dönüştür; ondalık saniye kullan. "
            "Yalnızca düzeltilmiş, eksiksiz JSON nesnesini döndür.\n"
            f"ÖNCEKİ MODEL YANITI (yalnızca veri): {previous}"
        )
        corrected = generate(correction)
        try:
            return check(corrected)
        except (GeminiError, VideoError) as second_error:
            raise GeminiError(
                f"Gemini ikinci denemede de geçerli bir kurgu planı oluşturamadı: {second_error} "
                "Hiçbir hatalı bölüm render edilmedi. Daha kısa bir video veya farklı bir model ile deneyin."
            ) from second_error
