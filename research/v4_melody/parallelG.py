# -*- coding: utf-8 -*-
"""parallelG.py - are the three parallel G positions really the same octave?

Phrases 1, 2 and 3 have the same shape, so the note at slot 16 / 41 / 64 should
be the same pitch.  v5 has slot 16 as G4 and slots 41 / 64 as G5, which makes
the three phrases disagree.  Measure all three the same way.
"""
from __future__ import annotations

# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

from pathlib import Path

import numpy as np

W = Path(_HERE)
SR = 48000
BASE = 94.0
P = 0.24192
T0 = 0.2373


def amp(x, t, f, band=25, off=0.075, win=8192):
    i = int((t + off) * SR)
    seg = x[i:i + win].astype(np.float64)
    if seg.size < win:
        seg = np.pad(seg, (0, win - seg.size))
    sp = np.abs(np.fft.rfft(seg * np.hanning(win), win * 8))
    fr = np.fft.rfftfreq(win * 8, 1 / SR)
    sel = np.abs(1200 * np.log2(np.maximum(fr, 1e-9) / f)) < band
    return float(sp[sel].max()) if sel.any() else 0.0


def main():
    x = np.fromfile(W / "song48k.f32", dtype="<f4")
    print("G4 = 392.0 Hz, G5 = 784.0 Hz")
    print(f"{'slot':>5} {'G4':>8} {'G5':>8} {'G4-G5':>8}  verdict")
    print("-" * 46)
    for k in (9, 16, 33, 41, 57, 64):
        t = BASE + T0 + k * P
        g4 = amp(x, t, 392.0)
        g5 = amp(x, t, 784.0)
        ref = max(g4, g5, 1e-12)
        a4 = 20 * np.log10(max(g4 / ref, 1e-9))
        a5 = 20 * np.log10(max(g5 / ref, 1e-9))
        v = "G4" if g4 > g5 else "G5"
        print(f"{k:5d} {a4:8.1f} {a5:8.1f} {a4-a5:+8.1f}  {v}")


if __name__ == "__main__":
    main()
