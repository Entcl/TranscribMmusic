# -*- coding: utf-8 -*-
"""slotdump.py - full spectrum listing for one slot, in the real song.

For a piano note the fundamental is normally the strongest partial, so the
melody note is the one whose own fundamental dominates.  We print every peak
with its level and, crucially, whether it is a harmonic of a lower peak.
"""
from __future__ import annotations

# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import sys
from pathlib import Path

import numpy as np

W = Path(_HERE)
SR = 48000
P = 0.24192
T0 = 0.2373
BASE = 94.0


def st(k):
    return T0 + k * P


def spec(x, t, win=8192, pad=8, off=0.085):
    i = int(t * SR)
    seg = x[i:i + win].astype(np.float64)
    if seg.size < win:
        seg = np.pad(seg, (0, win - seg.size))
    sp = np.abs(np.fft.rfft(seg * np.hanning(win), win * pad))
    return sp, np.fft.rfftfreq(win * pad, 1 / SR)


def peaks(sp, fr, lo=100.0, hi=4000.0, rel=0.01):
    sel = (fr >= lo) & (fr <= hi)
    s, f = sp[sel], fr[sel]
    out = []
    for i in range(2, s.size - 2):
        if s[i] > s[i-1] and s[i] >= s[i+1] and s[i] > rel * s.max():
            a, b, c = s[i-1], s[i], s[i+1]
            d = 0.5 * (a - c) / (a - 2*b + c) if (a - 2*b + c) else 0.0
            out.append((float(f[i] + d * (f[1] - f[0])), float(s[i])))
    out.sort(key=lambda z: -z[1])
    return out


def main(slots):
    x = np.fromfile(W / "song48k.f32", dtype="<f4")
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    for k in slots:
        sp, fr = spec(x, BASE + st(k))
        pk = peaks(sp, fr)
        if not pk:
            print(f"--- slot {k} t={BASE+st(k):.3f} (silent)")
            continue
        mx = pk[0][1]
        print(f"--- slot {k:3d}  t={BASE+st(k):7.3f} ---")
        for f, a in pk[:12]:
            m = 69 + 12 * np.log2(f / 440.0)
            pn = f"{names[int(round(m))%12]}{int(round(m))//12-1}"
            # which lower peak is this a harmonic of?
            par = ""
            for f2, a2 in pk:
                if f2 >= f * 0.95:
                    continue
                for n in range(2, 13):
                    if abs(1200 * np.log2(f / (f2 * n))) < 35:
                        par = f"  = {f2:6.1f}x{n}"
                        break
                if par:
                    break
            print(f"   {f:8.2f} Hz  {pn:>4} {20*np.log10(a/mx):6.1f} dB{par}")
        print()


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(args or [4, 16, 17, 3])
