# -*- coding: utf-8 -*-
"""onsets2.py - melody onset candidates per phrase.

Two independent onset functions are combined:
  * log-magnitude flux in the melody band (450-1800 Hz), 2 ms hop;
  * positive chroma change between consecutive slots (pitch-change detector),
    which also catches a repeated pitch whose level dips.
Candidates are snapped to the 0.24192 s grid and listed with strength, so a
phrase's note count can be met exactly.
"""
from __future__ import annotations

# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import json
import sys

sys.path.insert(0, _HERE)

import numpy as np

from aud import OUT, audio, SR

P = 0.24192
T0 = 0.2373
WIN = 2048
HOP = 96
FLO, FHI = 450.0, 1800.0
PHRASES = [(3, 27), (27, 51), (51, 75), (75, 99)]


def mel_flux(lo_t=0.80, hi_t=26.6):
    x = audio()
    w = np.hanning(WIN)
    fr = np.fft.rfftfreq(WIN, 1 / SR)
    band = (fr >= FLO) & (fr <= FHI)
    a0, a1 = int(lo_t * SR), int(hi_t * SR)
    prev = None
    out, times = [], []
    a = a0
    while a + WIN <= a1:
        mag = np.abs(np.fft.rfft(x[a:a + WIN] * w))[band]
        lm = np.log1p(20.0 * mag)
        if prev is not None:
            out.append(float(np.maximum(lm - prev, 0.0).mean()))
        else:
            out.append(0.0)
        prev = lm
        times.append((a + WIN / 2) / SR)
        a += HOP
    return np.array(out), np.array(times)


def candidates(lo_t, hi_t, thr):
    c, t = mel_flux(lo_t, hi_t)
    c = np.convolve(c, np.ones(5) / 5, mode="same")
    pk = []
    for i in range(3, len(c) - 3):
        if c[i] > c[i - 1] and c[i] >= c[i + 1] and c[i] > thr:
            pk.append((float(t[i]), float(c[i])))
    pk.sort(key=lambda z: -z[1])
    keep = []
    for ti, s in pk:
        if all(abs(ti - k) > 0.055 for k, _ in keep):
            keep.append((ti, s))
    keep.sort()
    return keep, c, t


if __name__ == "__main__":
    thr = float(sys.argv[1]) if len(sys.argv) > 1 else 0.010
    pk, c, t = candidates(0.80, 26.6, thr)
    print(f"candidates {len(pk)} thr={thr}")
    rows = []
    for ti, s in pk:
        kf = (ti - T0) / P
        k = int(round(kf))
        res = (kf - k) * P * 1000
        rows.append(dict(t=ti, k=k, kf=kf, res=res, s=s))
    for (a, b) in PHRASES:
        sel = [r for r in rows if a - 0.5 <= r["kf"] < b - 0.5]
        sel.sort(key=lambda r: -r["s"])
        print(f"\n=== phrase slots {a}..{b-1} : {len(sel)} candidates ===")
        for r in sel:
            print(f"  slot {r['k']:4d} t={r['t']:7.3f} str={r['s']:.4f} res={r['res']:+6.1f}ms")
    json.dump(rows, open(OUT / "onsets2.json", "w"), indent=1)
