"""Portrait interview presentation: conservative split detection, styling and timed captions."""
from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
import threading
from pathlib import Path

from gemini_support import GeminiError, parse_json_object, validate_profile
from video_engine import VideoError, probe_video

# Normalized split-screen geometry for the supplied television format.
# It is only used when the matching frame edges are detected.
SAMPLE_WIDTH, SAMPLE_HEIGHT, SAMPLE_FPS = 320, 180, 4
FRAME_BYTES = SAMPLE_WIDTH * SAMPLE_HEIGHT * 3
OUTPUT_WIDTH, OUTPUT_HEIGHT = 720, 1280


def validate_style_profile(profile):
    result = validate_profile(profile)
    p = profile.get("presentation")
    if isinstance(p, dict):
        layout = p.get("layout")
        if layout in ("source", "stacked_interview"):
            result["presentation"] = {
                "layout": layout,
                "center_captions": p.get("center_captions") is True,
                "guest_on_top": p.get("guest_on_top") is not False,
                "outro_observed": p.get("outro_observed") is True,
            }
    return result


def split_frame(frame):
    """Match the supplied format's blue outer frame and thin central divider."""
    if len(frame) != FRAME_BYTES:
        return False

    def blue(x, y, divider=False):
        i = (y * SAMPLE_WIDTH + x) * 3
        r, g, b = frame[i:i + 3]
        return r < (105 if divider else 65) and b - r >= 32 and b - g >= 22

    def average(coords, divider=False):
        return sum(blue(x, y, divider) for x, y in coords) / len(coords)

    ys = range(29, 131, 5)
    xs = range(22, 300, 7)
    outer_left = average([(4, y) for y in ys])
    outer_right = average([(315, y) for y in ys])
    top = average([(x, 15) for x in xs])
    bottom = average([(x, 141) for x in xs])
    central = max(average([(x, y) for y in ys], True) for x in (158, 159, 160, 161))
    # Also require scene content within both halves; reject blue title cards.
    interior_left = average([(x, y) for x in range(35, 145, 15) for y in ys])
    interior_right = average([(x, y) for x in range(175, 285, 15) for y in ys])
    return outer_left >= .5 and outer_right >= .85 and top >= .75 and bottom >= .75 and central >= .85 and max(interior_left, interior_right) < .55


def scan_split_ranges(source, duration):
    """Sample a low-resolution stream; leave ambiguous frames in the safe full view."""
    if duration > 3600:
        raise VideoError("Dikey kurgu için en fazla 60 dakika destekleniyor.")
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1",
           "-i", str(source), "-an", "-vf", f"fps={SAMPLE_FPS},scale={SAMPLE_WIDTH}:{SAMPLE_HEIGHT}",
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads", "1", "pipe:1"]
    flags = []
    deadline = max(90, min(900, int(duration * 2)))
    # Read one sampled frame at a time, avoiding a large raw-video disk file.
    timed_out = threading.Event()
    try:
        with tempfile.TemporaryFile() as errors:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors)
            def stop():
                timed_out.set()
                proc.kill()
            timer = threading.Timer(deadline, stop)
            timer.daemon = True
            timer.start()
            try:
                while (frame := proc.stdout.read(FRAME_BYTES)):
                    if len(frame) != FRAME_BYTES:
                        break
                    flags.append(split_frame(frame))
                code = proc.wait()
            finally:
                timer.cancel()
                proc.stdout.close()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if timed_out.is_set() or code:
                raise VideoError("Çift ekran analizi tamamlanamadı.")
    except OSError as exc:
        raise VideoError("Çift ekran analizi başlatılamadı.") from exc
    # Require at least 3 consecutive matches; use a conservative one-sample
    # margin on each end so neighboring single-camera shots aren't cropped.
    ranges = []
    start = None
    for idx, flag in enumerate(flags + [False]):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            if idx - start >= 3:
                a = (start + (1 if start else 0)) / SAMPLE_FPS
                b = min(duration, (idx - 1) / SAMPLE_FPS if idx < len(flags) else duration)
                if b > a:
                    ranges.append((a, b))
            start = None
    return ranges


def _finite_number(v):
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def map_captions(raw, plan, source_duration):
    """Validate source-time captions and map onto the actual concatenated timeline."""
    payload = parse_json_object(raw) if isinstance(raw, str) else raw
    rows = payload.get("captions") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or len(rows) > 1800:
        raise GeminiError("Altyazı listesi geçersiz.")
    captions = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        a, b, text = row.get("start"), row.get("end"), row.get("text")
        if not (_finite_number(a) and _finite_number(b) and 0 <= a < b <= source_duration + .05
                and .15 <= b - a <= 12 and isinstance(text, str)):
            continue
        text = " ".join(text.split())[:100]
        if not text:
            continue
        captions.append((a, min(b, source_duration), text))
    captions.sort()
    mapped = []
    output_start = 0.0
    for seg in plan["segments"]:
        start, end, speed = seg["start"], seg["end"], seg["speed"]
        for a, b, text in captions:
            # Do not display phrases that straddle cut boundaries: they may mention
            # speech which was trimmed. Timestamp rounding up to .08s is tolerated.
            if a < start - .08 or b > end + .08:
                continue
            left, right = max(a, start), min(b, end)
            if right - left < .15:
                continue
            oa = output_start + (left - start) / speed
            ob = output_start + (right - start) / speed
            if mapped and oa < mapped[-1]["end"]:
                oa = mapped[-1]["end"]
            if ob - oa >= .12:
                mapped.append({"start": round(oa, 3), "end": round(ob, 3), "text": text})
        output_start += (end - start) / speed
    return mapped


def caption_prompt(plan, duration):
    intervals = [[s["start"], s["end"]] for s in plan["segments"]]
    return f"""Videonun konuşmalarını aynen Türkçe yazıya aktar. Yalnızca korunacak zaman aralıklarındaki gerçek konuşmaları yaz.
Kaynak süresi: {duration:.3f} saniye. Korunacak kaynak aralıkları: {json.dumps(intervals)}
Her altyazı kısa, 2-7 kelimelik bir doğal ifade olsun. Zamanlar kaynak videonun başından itibaren toplam saniye olsun; yeniden kurgulanan videonun zamanı değil. Konuşmayı özetleme, değiştirme, uydurma veya çevirmeye çalışma. Anlaşılmayan bölümü atla. Aralıklar sıralı, çakışmasız, makul ve kesim sınırlarının içinde olmalı.
Yanıt yalnızca şu yapıda JSON olsun: {{"captions":[{{"start":1.1,"end":2.5,"text":"gerçekte söylenen kısa ifade"}}]}}. Örnek metni kullanma."""


def _ass_time(value):
    cs = max(0, round(value * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _write_ass(path, captions, duration):
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280
WrapStyle: 0
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Center,DejaVu Sans,38,&H00FFFFFF,&H00FFFFFF,&H00200065,&H00200065,-1,0,0,0,100,100,0,0,3,5,0,5,30,30,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    for row in captions:
        a, b, text = row["start"], min(row["end"], duration), row["text"]
        if b <= a:
            continue
        # Prevent model-defined ASS override codes and line breaks.
        text = re.sub(r"[\\{}\r\n]", " ", text)
        lines.append(f"Dialogue: 0,{_ass_time(a)},{_ass_time(b)},Center,,0,0,0,,{text}")
    path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


def portrait_interview(source, output, captions=(), guest_on_top=True, progress=None):
    """Keep sound and video timing; crop two real panels, never duplicate a single shot."""
    info = probe_video(source)
    if progress:
        progress("Çift ekranlı görüntüler tespit ediliyor...")
    ranges = scan_split_ranges(source, info.duration) if info.width > info.height else []
    # Center each real panel after removing broadcast margins/banners.
    # Source panels roughly cover x .05-.495 and .505-.95, y .135-.74.
    def panel(x):
        return (f"crop=trunc(iw*0.4375/2)*2:trunc(ih*0.60/2)*2:"
                f"trunc(iw*{x}/2)*2:trunc(ih*0.137/2)*2,"
                "scale=720:640:force_original_aspect_ratio=increase,"
                "crop=720:640,setsar=1")
    left, right = panel(.055), panel(.508)
    first = ("[right][left]" if guest_on_top else "[left][right]")
    with tempfile.TemporaryDirectory(prefix="portrait-") as work:
        caption_path = Path(work) / "caption.ass"
        fallback = "scale=720:1280:force_original_aspect_ratio=decrease,pad=720:1280:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1"
        if ranges:
            # The overlay activates only where a known two-panel layout is detected.
            enable = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in ranges)
            graph = (f"[0:v]split=3[l][r][f];[l]{left}[left];[r]{right}[right];"
                     f"{first}vstack=inputs=2[stack];[f]{fallback}[full];"
                     f"[full][stack]overlay=enable='{enable}'[portrait]")
        else:
            graph = f"[0:v]{fallback}[portrait]"
        if captions:
            _write_ass(caption_path, captions, info.duration)
            graph += f";[portrait]ass='{caption_path}'[out]"
            label = "[out]"
        else:
            label = "[portrait]"
        cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
               "-filter_complex_threads", "1", "-threads", "2", "-i", str(source),
               "-filter_complex", graph, "-map", label, "-map", "0:a?",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
               "-threads", "2", "-c:a", "copy", "-movflags", "+faststart", str(output)]
        if progress:
            progress("Dikey kadraj ve altyazılar işleniyor...")
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=max(180, min(1800, int(info.duration * 5))))
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise VideoError("Dikey video işleme zamanında tamamlanamadı.") from exc
        if p.returncode:
            raise VideoError("Dikey video oluşturulamadı. FFmpeg: " + p.stderr[-500:])
    result = probe_video(output)
    if (result.width, result.height) != (720, 1280) or result.has_audio != info.has_audio or abs(result.duration - info.duration) > .3:
        raise VideoError("Dikey çıktı doğrulanamadı.")
    return result, sum(b - a for a,b in ranges)
