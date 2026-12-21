# -*- coding: utf-8 -*-
"""disputed.py - spectrum checks on the slots where v3b and v5 disagree loudly.

For each disputed slot, print the strongest partials in the recording around the
two candidate fundamentals.  A real piano note shows its fundamental plus a
harmonic series; a wrong candidate shows nothing at f0 or 2*f0.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import numpy as np

SONG = _os.path.join(_DATA, "song48k.f32")
SR = 48000
BASE = 94.0
P, T0 = 0.24192, 0.2373
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def pn(p):
    return f'{NAMES[p % 12]}{p // 12 - 1}'


def f_of(p):
    return 440.0 * 2 ** ((p - 69) / 12.0)


def partial(x, t, f, off=0.055, win=8192):
    i = int((t + off) * SR)
    seg = x[i:i + win].astype(np.float64)
    if seg.size < win:
        return 0.0
    sp = np.abs(np.fft.rfft(seg * np.hanning(win), win * 4))
    fr = np.fft.rfftfreq(win * 4, 1 / SR)
    sel = np.abs(1200 * np.log2(np.maximum(fr, 1e-9) / f)) < 18
    return float(sp[sel].max()) if sel.any() else 0.0


def main():
    x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    cases = [
        (18, 69, 71, 'A4', 'B4'),      # v3b A4 vs v5 B4  (the leading tone)
        (43, 72, 71, 'C5', 'B4'),
        (66, 69, 71, 'A4', 'B4'),
        (41, 67, 79, 'G4', 'G5'),      # octave lift
        (74, 72, 67, 'C5', 'G4'),
        (78, 79, 76, 'G5', 'E5'),
        (52, 76, 81, 'E5', 'A5'),
        (5, 81, 72, 'A5', 'C5'),
    ]
    print(f"{'slot':>5} {'t':>8}  {'cand A':>6} {'A1':>6} {'A2':>6} | "
          f"{'cand B':>6} {'B1':>6} {'B2':>6}  verdict")
    print('-' * 78)
    for k, pa, pb, na, nb in cases:
        t = BASE + T0 + k * P
        fa, fb = f_of(pa), f_of(pb)
        a1, a2 = partial(x, t, fa), partial(x, t, 2 * fa)
        b1, b2 = partial(x, t, fb), partial(x, t, 2 * fb)
        # score: fundamental + half the 2nd harmonic
        sa = a1 + 0.5 * a2
        sb = b1 + 0.5 * b2
        ref = max(sa, sb, 1e-12)
        verdict = na if sa > sb * 1.4 else (nb if sb > sa * 1.4 else 'unclear')
        print(f'{k:5d} {t:8.3f}  {na:>6} {20 * np.log10(a1 / ref + 1e-9):6.1f}'
              f' {20 * np.log10(a2 / ref + 1e-9):6.1f} | '
              f'{nb:>6} {20 * np.log10(b1 / ref + 1e-9):6.1f}'
              f' {20 * np.log10(b2 / ref + 1e-9):6.1f}  {verdict}')


if __name__ == '__main__':
    main()
