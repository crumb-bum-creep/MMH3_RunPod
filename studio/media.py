"""ffmpeg / Pillow helpers: probing, thumbnails, last-frame extraction."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg"}


def kind(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXT:
        return "image"
    if ext in VIDEO_EXT:
        return "video"
    if ext in AUDIO_EXT:
        return "audio"
    return "other"


def _tmp_path(dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{dst.stem}.", suffix=dst.suffix or ".tmp", dir=dst.parent)
    os.close(fd)
    return Path(name)


def probe(path: Path) -> dict[str, Any]:
    """{duration, width, height, has_audio, has_video} (missing keys when unknown)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode != 0 or not out.stdout.strip():
            return {}
        data = json.loads(out.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}
    info: dict[str, Any] = {"has_audio": False, "has_video": False}
    for s in data.get("streams") or []:
        if s.get("codec_type") == "audio":
            info["has_audio"] = True
        elif s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic") != 1:
            info["has_video"] = True
            info.setdefault("width", s.get("width"))
            info.setdefault("height", s.get("height"))
    try:
        info["duration"] = round(float((data.get("format") or {}).get("duration")), 2)
    except (TypeError, ValueError):
        pass
    return info


def image_thumb(src: Path, dst: Path, size: int = 360) -> bool:
    from PIL import Image, ImageOps

    tmp: Path | None = None
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((size, size))
            tmp = _tmp_path(dst)
            im.save(tmp, "JPEG", quality=82)
        if not tmp.exists() or tmp.stat().st_size == 0:
            return False
        os.replace(tmp, dst)
        tmp = None
        return True
    except Exception:
        return False
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def video_thumb(src: Path, dst: Path, size: int = 360, at: float = 0.5) -> bool:
    tmp = _tmp_path(dst)
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", str(at), "-i", str(src), "-frames:v", "1",
           "-vf", f"scale='min({size},iw)':-2", "-q:v", "4", str(tmp)]
    try:
        subprocess.run(cmd, capture_output=True, timeout=60, check=True)
        if tmp.exists() and tmp.stat().st_size > 0:
            os.replace(tmp, dst)
            return True
    except (OSError, subprocess.SubprocessError):
        pass
    finally:
        tmp.unlink(missing_ok=True)
    # very short clips: seeking past the end yields nothing (even with exit 0), retry at 0
    if at:
        return video_thumb(src, dst, size, 0)
    return False


def cut(src: Path, dst: Path, start: float, seconds: float, keep_audio: bool = True) -> bool:
    """Write [start, start + seconds) of a video as an H.264 mp4 (re-encoded, so the cut is exact)."""
    tmp = _tmp_path(dst)
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-i", str(src), "-t", f"{seconds:.3f}",
           "-map", "0:v:0", *(["-map", "0:a:0?"] if keep_audio else ["-an"]),
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p",
           *(["-c:a", "aac", "-b:a", "192k"] if keep_audio else []), "-movflags", "+faststart", str(tmp)]
    try:
        subprocess.run(cmd, capture_output=True, timeout=300, check=True)
        if not tmp.exists() or tmp.stat().st_size == 0:
            return False
        os.replace(tmp, dst)
        return True
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        tmp.unlink(missing_ok=True)


def first_frame(src: Path, dst: Path) -> bool:
    tmp = _tmp_path(dst)
    try:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-frames:v", "1", str(tmp)],
                       capture_output=True, timeout=60, check=True)
        if not tmp.exists() or tmp.stat().st_size == 0:
            return False
        os.replace(tmp, dst)
        return True
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        tmp.unlink(missing_ok=True)


def last_frame(src: Path, dst: Path) -> bool:
    """Write the final frame of a video as PNG (for 'continue from last frame')."""
    tmp = _tmp_path(dst)
    cmd = ["ffmpeg", "-y", "-v", "error", "-sseof", "-0.5", "-i", str(src),
           "-update", "1", "-frames:v", "999", str(tmp)]
    try:
        subprocess.run(cmd, capture_output=True, timeout=120, check=True)
        if not tmp.exists() or tmp.stat().st_size == 0:
            return False
        os.replace(tmp, dst)
        return True
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        tmp.unlink(missing_ok=True)
