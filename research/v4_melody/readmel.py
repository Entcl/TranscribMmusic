# -*- coding: utf-8 -*-
"""readmel.py - melody pitch at each onset slot, by spectral difference.

At an onset slot the newly struck melody note adds partials that were not
present just before.  Comparing the peak sets before and after the attack, and
keeping only peaks whose level rose sharply in the melody register, identifies
the melody pitch at that slot.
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

from aud import OUT, find_peaks, pname, spectrum

P = 0.24192
T0 = 0.2373
FLO, FHI = 380.0, 1900.0


def st(k):
    return T0 + k * P


def peaks_at(t, win=4096, pad=8):
    sp, fr = spectrum(t, win=win, pad=pad)
    pf, pa = find_peaks(sp, fr, FLO, FHI, 0.003)
    return pf, pa


def new_peaks(k, pre=0.035, post=0.075, rise_db=7.0):
    fa, aa = peaks_at(st(k) - pre)
    fb, ab = peaks_at(st(k) + post)
    if len(fb) == 0:
        return [], 0.0
    mx = ab.max()
    out = []
    for f, a in zip(fb, ab):
        # matching level before the attack
        if len(fa):
            c = np.abs(1200 * np.log2(fa / f))
            j = int(np.argmin(c))
            before = aa[j] if c[j] < 55 else 0.0
        else:
            before = 0.0
        rise = 20 * np.log10((a + 1e-9) / (before + 1e-9))
        if rise >= rise_db:
            out.append((float(f), float(a), float(rise)))
    out.sort(key=lambda z: -z[1])
    return out, float(mx)


def midi(f):
    return 69 + 12 * np.log2(max(f, 1e-9) / 440.0)


if __name__ == "__main__":
    slots = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else None
    if slots is None:
        ons = json.loads((OUT / "onsets2.json").read_text(encoding="utf-8"))
        slots = sorted({r["k"] for r in ons if r["s"] >= 0.15})
    rows = []
    for k in slots:
        nw, mx = new_peaks(k)
        s = " ".join(f"{pname(int(round(midi(f)))):>4}"
                     f"{20*np.log10(max(a/mx,1e-4)):5.0f}"
                     f"(+{r:4.0f}dB,{f:5.0f})" for f, a, r in nw[:5])
        print(f"{k:4d} {st(k):7.3f} | {s}")
        rows.append(dict(k=k, new=[[f, a, r] for f, a, r in nw]))
    json.dump(rows, open(OUT / "readmel.json", "w"), indent=1)
