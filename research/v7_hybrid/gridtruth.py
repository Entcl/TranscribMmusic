# -*- coding: utf-8 -*-
"""gridtruth.py - is the recording itself quantised?

If the source performance sits on a fixed 0.24192 s grid, then a transcription
placed on that grid is metrically "correct" and one that is not is "loose".
Measure the phase of every detected attack in the recording relative to the
grid, and the grid's own stability over the 26 s.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import sys

import numpy as np

ONE = _DATA
MIX = ONE + r'\abc_orig_v3b_v5.wav'
NFFT = 2048
HOP = 128
P, T0 = 0.24192, 0.2373


def rd(p):
    import wave
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def flux(x, sr, f0, f1):
    n = 1 + (len(x) - NFFT) // HOP
    w = np.hanning(NFFT)
    fr = np.fft.rfftfreq(NFFT, 1 / sr)
    sel = (fr >= f0) & (fr <= f1)
    prev = None
    out = np.zeros(n)
    for i in range(n):
        mag = np.abs(np.fft.rfft(x[i * HOP:i * HOP + NFFT] * w))[sel]
        if prev is not None:
            out[i] = float(np.maximum(mag - prev, 0).sum())
        prev = mag
    return out


def onsets(env, sr, ratio=0.10, gap_s=0.10):
    if env.max() <= 0:
        return []
    thr = env.max() * ratio
    fps = sr / HOP
    gap = int(gap_s * fps)
    idx = []
    i = 0
    while i < len(env):
        if env[i] > thr:
            j = i
            while j < len(env) and env[j] > thr:
                j += 1
            k = i + int(np.argmax(env[i:j]))
            if not idx or k - idx[-1] >= gap:
                idx.append(k)
            i = j
        else:
            i += 1
    return np.array([k / fps for k in idx])


def main():
    mix, sr = rd(MIX)
    s1 = mix[0:int(26.2 * sr)]
    mel = onsets(flux(s1, sr, 400, 1600), sr)
    low = onsets(flux(s1, sr, 55, 220), sr)
    print(f'melody attacks {len(mel)}, bass attacks {len(low)}')

    # 1. phase relative to the grid
    for nm, arr in (('melody', mel), ('bass', low)):
        ph = np.mod(arr - T0, P)
        ph = np.minimum(ph, P - ph) * 1000
        print(f'\n{nm}: distance to the 0.24192 s grid')
        print(f'   median {np.median(ph):5.1f} ms   mean {ph.mean():5.1f} ms'
              f'   <=10 ms {100 * (ph <= 10).mean():5.1f}%'
              f'   <=25 ms {100 * (ph <= 25).mean():5.1f}%'
              f'   (random would be 25 ms median)')

    # 2. the same test against a grid of half that step (the beat, 0.48384 s)
    for nm, arr in (('melody', mel), ('bass', low)):
        ph = np.mod(arr - T0, 2 * P)
        ph = np.minimum(ph, 2 * P - ph) * 1000
        print(f'{nm}: distance to the 0.48384 s beat grid  median '
              f'{np.median(ph):5.1f} ms  <=10 ms {100 * (ph <= 10).mean():4.0f}%')

    # 3. grid drift: fit onset index vs time and look at the residual slope
    print('\n--- tempo drift over the clip ---')
    for nm, arr in (('melody', mel), ('bass', low)):
        k = np.round((arr - T0) / P)
        # linear fit t = a + b*k
        b, a = np.polyfit(k, arr, 1)
        res = arr - (a + b * k)
        print(f'{nm}: fitted slot {b * 1000:.2f} ms (nominal {P * 1000:.2f}),'
              f' residual sd {res.std() * 1000:5.1f} ms, max {np.abs(res).max() * 1000:5.1f} ms')

    # 4. the IOI histogram of the detected melody attacks
    ioi = np.diff(mel)
    print(f'\nmelody attack IOI: min {ioi.min() * 1000:.0f} ms, '
          f'median {np.median(ioi) * 1000:.0f} ms, max {ioi.max() * 1000:.0f} ms')
    print(f'   within +-8 ms of a multiple of {P * 1000:.1f} ms: '
          f'{100 * (np.min(np.abs(ioi[:, None] - P * np.arange(1, 12)[None, :]), axis=1) <= 0.008).mean():.0f}%')


if __name__ == '__main__':
    main()
