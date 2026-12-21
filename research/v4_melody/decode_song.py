# -*- coding: utf-8 -*-
"""decode_song.py - decode the full source mp3 once and cache it.

Uses the ffmpeg binary bundled with imageio_ffmpeg (no PATH install needed).
Writes 48 kHz mono float32 to melody_v4/song48k.f32 and a small json sidecar
with the true duration, so every later analysis reads the cache instead of
re-decoding a 10 MB mp3.
"""
from __future__ import annotations

# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import json
import subprocess
from pathlib import Path

import numpy as np

SRC = Path(_os.environ.get(
    "SONG_MP3",
    r"C:\Users\q1273\Music\秦澜 - 黄昏之时（钢琴版）.mp3",
))
OUT = Path(_DATA)
SR = 48000


def main():
    import imageio_ffmpeg

    exe = imageio_ffmpeg.get_ffmpeg_exe()
    print("ffmpeg:", exe)
    cmd = [exe, "-v", "error", "-i", str(SRC),
           "-f", "f32le", "-acodec", "pcm_f32le",
           "-ac", "1", "-ar", str(SR), "-"]
    p = subprocess.run(cmd, capture_output=True, check=True)
    x = np.frombuffer(p.stdout, dtype="<f4").astype(np.float32)
    OUT.mkdir(exist_ok=True)
    (OUT / "song48k.f32").write_bytes(x.tobytes())
    info = {"src": str(SRC), "sr": SR, "n": int(x.size),
            "dur": float(x.size / SR),
            "peak": float(np.abs(x).max()),
            "rms": float(np.sqrt((x.astype(np.float64) ** 2).mean()))}
    (OUT / "song.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
