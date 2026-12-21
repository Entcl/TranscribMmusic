# -*- coding: utf-8 -*-
"""attack.py - precise attack time of one partial, with a short window.

For a given MIDI pitch, track the amplitude of its fundamental with a 21 ms
window and a 2.5 ms hop, and report where it rises through half its local peak.
That gives the note's real onset to within a few ms, so the slot assignment
(v3b: k+0.9, v5: k+0.0) can be tested against the recording.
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
WIN = 1024
HOP = 120
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def pn(p):
    return f'{NAMES[p % 12]}{p // 12 - 1}'


def f_of(p):
    return 440.0 * 2 ** ((p - 69) / 12.0)


def track(x, t0, t1, pitch):
    f = f_of(pitch)
    n = int((t1 - t0) * SR / HOP)
    fr = np.fft.rfftfreq(WIN, 1 / SR)
    sel = np.abs(1200 * np.log2(np.maximum(fr, 1e-9) / f)) < 25
    vals = []
    for i in range(n):
        s = int((BASE + t0) * SR) + i * HOP
        if s + WIN > len(x):
            break
        sp = np.abs(np.fft.rfft(x[s:s + WIN] * np.hanning(WIN)))
        vals.append(float(sp[sel].max()) if sel.any() else 0.0)
    return np.array(vals)


def attack_time(x, t0, t1, pitch):
    v = track(x, t0, t1, pitch)
    if v.size == 0:
        return None, None
    peak = v.max()
    if peak <= 0:
        return None, None
    half = peak * 0.5
    k = int(np.argmax(v >= half))
    t = t0 + k * HOP / SR
    # refine: linear interpolation between k-1 and k
    if k > 0 and v[k] != v[k - 1]:
        frac = (half - v[k - 1]) / (v[k] - v[k - 1])
        t = t0 + (k - 1 + frac) * HOP / SR
    return t, 20 * np.log10(peak + 1e-12)


def main():
    x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    P, T0 = 0.24192, 0.2373
    print('A5 (slot 4 in v5 = 1.205 s, slot 4.9 in v3b = 1.422 s)')
    for lo, hi, tag in ((0.9, 1.6, 'phrase 1'), (6.7, 7.6, 'phrase 2'),
                        (12.5, 13.4, 'phrase 3')):
        t, db = attack_time(x, lo, hi, 81)
        print(f'  {tag}: A5 attack {t:.3f} s   '
              f'(v5 slot {round((t - T0) / P, 2)} = {T0 + round((t - T0) / P) * P:.3f})'
              f'   peak {db:.1f} dB')

    print('\nother melody pitches, phrase 1')
    for p, lo, hi in ((72, 0.85, 1.35), (74, 1.30, 1.80), (76, 1.75, 2.25),
                      (72, 2.05, 2.45), (79, 2.25, 2.75), (76, 2.75, 3.25),
                      (74, 3.05, 3.55), (72, 3.35, 3.85), (67, 3.90, 4.40)):
        t, db = attack_time(x, lo, hi, p)
        if t is None:
            print(f'  {pn(p)}: not found')
            continue
        print(f'  {pn(p):3s} attack {t:6.3f} s  slot {(t - T0) / P:6.2f}  '
              f'peak {db:6.1f} dB')

    print('\nbass pitches (below G4), phrase 1')
    for p, lo, hi in ((62, 0.85, 1.40), (62, 1.30, 1.85), (64, 2.20, 2.75),
                      (62, 2.70, 3.25), (64, 3.20, 3.75), (57, 3.70, 4.25)):
        t, db = attack_time(x, lo, hi, p)
        if t is None:
            print(f'  {pn(p)}: not found')
            continue
        print(f'  {pn(p):3s} attack {t:6.3f} s  slot {(t - T0) / P:6.2f}  '
              f'peak {db:6.1f} dB')


if __name__ == '__main__':
    main()
