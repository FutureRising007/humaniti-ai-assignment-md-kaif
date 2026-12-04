"""FFmpeg pre-processing: shrink the recording for the model and extract cheap objective telemetry.

A 1080p/25fps hour-long class (~150-350 MB) becomes a ~15 MB 360p/1fps file with mono 16 kHz audio.
Nothing the rubric needs (background, face, lighting, shared screen, voice) is lost at that size.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .transcript import fmt_ts


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("FFmpeg not found on PATH.")
    return exe


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(out)
    types = {s.get("codec_type") for s in data.get("streams", [])}
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    return {
        "duration": float(data.get("format", {}).get("duration", 0) or 0),
        "has_video": "video" in types,
        "has_audio": "audio" in types,
        "width": v.get("width"),
        "height": v.get("height"),
    }


def transcode(src: Path, dst: Path, height: int = 360, fps: float = 1.0) -> Path:
    cmd = [
        _ffmpeg(), "-v", "error", "-y", "-i", str(src),
        "-vf", f"fps={fps},scale=-2:{height}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ac", "1", "-ar", "16000", "-b:a", "32k",
        "-movflags", "+faststart", str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return dst


@dataclass
class MediaTelemetry:
    duration_s: float
    mean_brightness: float  # 0-255, whole frame (screen-share frames included)
    dark_frame_ratio: float  # frames with mean luminance < 50
    frozen_spans: list[tuple[float, float]] = field(default_factory=list)  # visually static >= 60s
    speech_active_ratio: float = 0.0  # seconds with audible audio
    loudness_variation: float = 0.0  # coefficient of variation of per-second RMS among active seconds
    longest_silence_s: float = 0.0

    def to_prompt_block(self) -> str:
        return "\n".join([
            f"- Recording length: {fmt_ts(self.duration_s)}",
            f"- Mean frame brightness: {self.mean_brightness:.0f}/255; frames darker than 50/255: {self.dark_frame_ratio:.0%}"
            " (whole-frame metric; screen-sharing affects it)",
            f"- Visually static spans >= 60s: {', '.join(f'{fmt_ts(a)}-{fmt_ts(b)}' for a, b in self.frozen_spans[:8]) or 'none'}",
            f"- Seconds with audible audio: {self.speech_active_ratio:.0%}; longest silence: {self.longest_silence_s:.0f}s;"
            f" loudness variation (CV): {self.loudness_variation:.2f}",
        ])


def telemetry(small: Path, duration: float) -> MediaTelemetry:
    """Computed from the already-downscaled file, so it is fast."""
    ff = _ffmpeg()
    w, h = 32, 18
    raw = subprocess.run(
        [ff, "-v", "error", "-i", str(small), "-vf", f"fps=1,scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout
    frames = np.frombuffer(raw, dtype=np.uint8)
    n = len(frames) // (w * h)
    frames = frames[: n * w * h].reshape(n, w * h).astype(np.float32) if n else np.zeros((1, w * h), np.float32)
    lum = frames.mean(axis=1)
    diff = np.abs(np.diff(frames, axis=0)).mean(axis=1) if n > 1 else np.zeros(0)
    frozen, start = [], None
    for i, d in enumerate(diff):
        if d < 0.6:
            start = i if start is None else start
        else:
            if start is not None and i - start >= 60:
                frozen.append((float(start), float(i)))
            start = None
    if start is not None and len(diff) - start >= 60:
        frozen.append((float(start), float(len(diff))))

    sr = 8000
    pcm = subprocess.run(
        [ff, "-v", "error", "-i", str(small), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
        capture_output=True, check=True,
    ).stdout
    a = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    secs = len(a) // sr
    if secs:
        rms = np.sqrt((a[: secs * sr].reshape(secs, sr) ** 2).mean(axis=1))
        thr = max(0.01, float(np.percentile(rms, 20)) * 1.5)
        active = rms > thr
        longest = cur = 0
        for on in active:
            cur = 0 if on else cur + 1
            longest = max(longest, cur)
        act = rms[active]
        cv = float(act.std() / act.mean()) if act.size and act.mean() > 0 else 0.0
        active_ratio = float(active.mean())
    else:
        longest, cv, active_ratio = 0, 0.0, 0.0

    return MediaTelemetry(
        duration_s=duration,
        mean_brightness=float(lum.mean()),
        dark_frame_ratio=float((lum < 50).mean()),
        frozen_spans=frozen,
        speech_active_ratio=active_ratio,
        loudness_variation=cv,
        longest_silence_s=float(longest),
    )
