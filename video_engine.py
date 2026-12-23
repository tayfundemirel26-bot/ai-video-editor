"""Validated edit plans and deterministic FFmpeg MP4 rendering."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


class VideoError(RuntimeError):
    pass


@dataclass(frozen=True)
class VideoInfo:
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool


def _number(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VideoError(f"{field}: geçerli bir sayı olmalı.")
    try:
        number = float(value)
    except OverflowError as exc:
        raise VideoError(f"{field}: sayı çok büyük.") from exc
    if not math.isfinite(number):
        raise VideoError(f"{field}: sonlu bir sayı olmalı.")
    return number


def validate_plan(plan, duration: float) -> dict:
    """Reject bad AI plans rather than silently producing incorrect footage."""
    if not isinstance(plan, dict):
        raise VideoError("Kurgu planı bir JSON nesnesi olmalı.")
    segments = plan.get("segments")
    if not isinstance(segments, list) or not segments:
        raise VideoError("Kurgu planında geçerli bölüm yok.")
    if len(segments) > 300:
        raise VideoError("Kurgu planında en fazla 300 bölüm olabilir.")
    duration = _number(duration, "Video süresi")
    if duration <= 0:
        raise VideoError("Video süresi pozitif olmalı.")
    validated = []
    for index, segment in enumerate(segments, 1):
        prefix = f"Bölüm {index}"
        if not isinstance(segment, dict):
            raise VideoError(f"{prefix}: JSON nesnesi olmalı.")
        start = _number(segment.get("start"), f"{prefix} başlangıcı")
        end = _number(segment.get("end"), f"{prefix} bitişi")
        speed = _number(segment.get("speed", 1.0), f"{prefix} hızı")
        zoom = _number(segment.get("zoom_factor", 1.0), f"{prefix} yakınlaştırması")
        if not (0 <= start < end <= duration + 0.05):
            raise VideoError(f"{prefix}: zaman aralığı video sınırları dışında (0–{duration:.2f} sn).")
        end = min(end, duration)
        if end - start < 0.1:
            raise VideoError(f"{prefix}: en az 0,1 saniye olmalı.")
        if not 0.75 <= speed <= 2:
            raise VideoError(f"{prefix}: hız 0,75–2 aralığında olmalı.")
        if not 1 <= zoom <= 1.25:
            raise VideoError(f"{prefix}: yakınlaştırma 1–1,25 aralığında olmalı.")
        reason = segment.get("reason", "")
        if not isinstance(reason, str):
            raise VideoError(f"{prefix}: açıklama metin olmalı.")
        validated.append({"start": start, "end": end, "speed": speed, "zoom_factor": zoom, "reason": reason})
    summary = plan.get("edit_summary", "")
    if not isinstance(summary, str):
        raise VideoError("Kurgu özeti metin olmalı.")
    return {"edit_summary": summary, "segments": validated}


def check_tools():
    missing = [name for name in ("ffmpeg", "ffprobe") if not shutil.which(name)]
    if missing:
        raise VideoError("Eksik video aracı: " + ", ".join(missing) + ". FFmpeg kurulumunu kontrol edin.")


def _run(args, timeout=300):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        raise VideoError(f"{args[0]} zaman aşımına uğradı ({timeout} sn).") from exc
    except OSError as exc:
        raise VideoError(f"{args[0]} çalıştırılamadı: {exc}") from exc
    if result.returncode:
        raise VideoError(f"{args[0]} hatası: {result.stderr.strip()[-1500:]}")
    return result.stdout


def probe_video(path: Path) -> VideoInfo:
    check_tools()
    raw = _run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)], timeout=30)
    try:
        meta = json.loads(raw)
        streams = meta["streams"]
        video = next(s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic"))
        try:
            duration = float(video.get("duration", "N/A"))
        except (TypeError, ValueError):
            duration = float(meta["format"]["duration"])
        width, height = int(video["width"]), int(video["height"])
        try:
            sar = Fraction(video.get("sample_aspect_ratio", "1:1").replace(":", "/"))
            if sar > 0:
                width = round(width * float(sar))
        except (ValueError, ZeroDivisionError, AttributeError):
            pass
        rotation = next((s["rotation"] for s in video.get("side_data_list", []) if "rotation" in s), video.get("tags", {}).get("rotate", 0))
        if round(float(rotation)) % 180 == 90:
            width, height = height, width
        try:
            fps = float(Fraction(video.get("avg_frame_rate") or "0/1"))
        except (ValueError, ZeroDivisionError):
            fps = 0
        fps = min(60.0, max(15.0, fps or 30.0))
        width, height = width // 2 * 2, height // 2 * 2
        if not (math.isfinite(duration) and duration > 0 and width >= 2 and height >= 2):
            raise ValueError("invalid metadata")
        # Cap the larger dimension, preserving aspect ratio, for predictable memory use.
        if max(width, height) > 1920:
            factor = 1920 / max(width, height)
            width, height = max(2, int(width * factor) // 2 * 2), max(2, int(height * factor) // 2 * 2)
        return VideoInfo(duration, width, height, fps, any(s.get("codec_type") == "audio" for s in streams))
    except (KeyError, StopIteration, TypeError, ValueError, OverflowError) as exc:
        raise VideoError("Video akışı veya süresi okunamadı. Dosya formatını kontrol edin.") from exc


def _attach_audio(source, video_only, target, segment, duration, work, index, timeout):
    """Render finite PCM audio separately, align its sample count, then mux."""
    speed = segment["speed"]
    # Keep individual atempo factors below 2 (multiple versions exhibit edge
    # cases at atempo=2). Factoring preserves pitch and the requested tempo.
    factors = [math.sqrt(speed)] * 2 if speed >= 1.5 else [speed]
    filters = ["asetpts=PTS-STARTPTS"] + [f"atempo={factor:.12f}" for factor in factors]
    filters += ["aresample=48000"]
    raw = work / f"raw_audio_{index:04d}.pcm"
    aligned = work / f"aligned_audio_{index:04d}.pcm"
    common = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    _run(common + ["-filter_threads", "1", "-ss", f"{segment['start']:.6f}",
                   "-t", f"{segment['end'] - segment['start']:.6f}", "-i", str(source),
                   "-map", "0:a:0", "-vn", "-af", ",".join(filters),
                   "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", "-f", "s16le", str(raw)], timeout=timeout)
    # 16-bit interleaved stereo: four bytes per sample frame. Pad only the
    # genuinely missing tail with zero-valued PCM; no infinite FFmpeg source.
    remaining = round(duration * 48000) * 4
    try:
        if raw.stat().st_size % 4:
            raise VideoError("Ses verisi tam örnek çerçeveleri içermiyor.")
        with raw.open("rb") as inp, aligned.open("wb") as out:
            while remaining:
                chunk = inp.read(min(remaining, 262144))
                if not chunk:
                    chunk = bytes(min(remaining, 262144))
                out.write(chunk)
                remaining -= len(chunk)
    except OSError as exc:
        raise VideoError("Geçici ses dosyası okunamadı veya yazılamadı.") from exc
    _run(common + ["-i", str(video_only), "-f", "s16le", "-ar", "48000", "-ac", "2", "-i", str(aligned),
                   "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                   "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(target)], timeout=timeout)
    raw.unlink(missing_ok=True)
    aligned.unlink(missing_ok=True)
    video_only.unlink(missing_ok=True)


def render_video(source: Path, output: Path, plan: dict, progress=None, timeout: int = 300) -> VideoInfo:
    info = probe_video(source)
    segments = validate_plan(plan, info.duration)["segments"]
    with tempfile.TemporaryDirectory(prefix="video-edit-") as directory:
        work = Path(directory)
        files = []
        total_seconds = sum((s["end"] - s["start"]) / s["speed"] for s in segments)
        if total_seconds > 3600:
            raise VideoError("Tek bir çıktının süresi en fazla 60 dakika olabilir.")
        for index, seg in enumerate(segments):
            duration = seg["end"] - seg["start"]
            speed, zoom = seg["speed"], seg["zoom_factor"]
            target_duration = duration / speed
            target = work / f"part_{index:04d}.mp4"
            # Normalize display dimensions before cropping, then scale back to the same canvas.
            filters = [
                f"scale={info.width}:{info.height}:flags=lanczos", "setsar=1",
                f"crop=trunc(iw/{zoom}/2)*2:trunc(ih/{zoom}/2)*2",
                f"scale={info.width}:{info.height}:flags=lanczos",
                "setsar=1", f"setpts=(PTS-STARTPTS)/{speed}",
                f"fps={info.fps:.6f}", "format=yuv420p",
            ]
            cmd = [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-filter_threads", "1", "-ss", f"{seg['start']:.6f}", "-t", f"{duration:.6f}", "-i", str(source),
                "-map", "0:V:0", "-map_metadata", "-1", "-vf", ",".join(filters),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-threads", "2",
            ]
            # Render video and audio independently: FFmpeg builds differ in how
            # combined audio/video filter graphs signal EOF while changing speed.
            video_only = work / f"video_{index:04d}.mp4" if info.has_audio else target
            cmd += ["-an", "-t", f"{target_duration:.6f}", str(video_only)]
            try:
                _run(cmd, timeout=timeout)
                if info.has_audio:
                    video_duration = probe_video(video_only).duration
                    _attach_audio(source, video_only, target, seg, video_duration, work, index, timeout)
                part_info = probe_video(target)
                if part_info.has_audio != info.has_audio:
                    raise VideoError("Ses akışı korunamadı.")
            except VideoError as exc:
                raise VideoError(f"Bölüm {index + 1} işlenemedi: {exc}") from exc
            files.append(target)
            if progress:
                progress((index + 1) / (len(segments) + 1), f"Bölüm {index + 1}/{len(segments)} işlendi")
        listing = work / "concat.txt"
        listing.write_text("".join(f"file '{item.name}'\n" for item in files), encoding="utf-8")
        final = work / "final.mp4"
        _run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
              "-safe", "1", "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(final)], timeout=timeout)
        result = probe_video(final)
        if (result.width, result.height, result.has_audio) != (info.width, info.height, info.has_audio):
            raise VideoError("Çıktı formatı doğrulaması başarısız.")
        tolerance = max(0.3, len(segments) * 0.12)
        if abs(result.duration - total_seconds) > tolerance:
            raise VideoError("Çıktı süresi kurgu planıyla uyumlu değil.")
        shutil.copyfile(final, output)
        if progress:
            progress(1.0, "Video hazır")
        return result
