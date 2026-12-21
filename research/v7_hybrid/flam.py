# -*- coding: utf-8 -*-
"""flam.py - measure melody-vs-bass onset timing in the three segments.

Band-split spectral-flux onset detection:
  low  band  60-220 Hz   -> bass / left hand
  high band 500-1200 Hz  -> melody / right hand (C5..A5)

For each high-band onset, the nearest low-band onset is found.  A real pianist
strikes both hands together, so a healthy distribution peaks near 0 ms.  A
constant offset means the melody layer sits on a grid that is not the beat.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import sys
import wave

import numpy as np

sys.path.insert(0, _PROJ)
import render_wav as rw

MIX = _os.path.join(_DATA, "abc_orig_v3b_v5.wav")
SR = 44100
NFFT = 2048
HOP = 256


def rd(p):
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
        seg = x[i * HOP:i * HOP + NFFT] * w
        mag = np.abs(np.fft.rfft(seg))[sel]
        if prev is not None:
            d = mag - prev
            out[i] = float(np.maximum(d, 0).sum())
        prev = mag
    return out


def onsets(env, thresh_ratio=0.12, min_gap_s=0.09, sr=SR):
    if env.max() <= 0:
        return []
    thr = env.max() * thresh_ratio
    fps = sr / HOP
    gap = int(min_gap_s * fps)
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
    return [k / fps for k in idx]


def report(name, x, sr):
    lo = onsets(flux(x, sr, 60, 220))
    hi = onsets(flux(x, sr, 500, 1200))
    print(f'\n===== {name} =====')
    print(f'  bass onsets {len(lo)}   melody onsets {len(hi)}')
    if not lo or not hi:
        return
    gaps = []
    for t in hi:
        d = min(lo, key=lambda b: abs(b - t))
        gaps.append((t - d) * 1000)
    gaps = np.array(gaps)
    # only consider gaps that are clearly "same attack" (< 120 ms)
    near = gaps[np.abs(gaps) <= 120]
    print(f'  melody-bass gap, all:    mean {gaps.mean():+7.1f} ms  '
          f'median {np.median(gaps):+7.1f} ms')
    print(f'  gap within +-120 ms:     n={len(near):3d}  '
          f'mean {near.mean():+7.1f} ms  median {np.median(near):+7.1f} ms')
    hist, edges = np.histogram(gaps, bins=np.arange(-250, 260, 50))
    for h, e in zip(hist, edges[:-1]):
        bar = '#' * int(h)
        print(f'    {e:+5.0f}..{e + 50:+5.0f} ms  {h:3d} {bar}')


def main():
    mix, sr = rd(MIX)
    segs = {'S1 original recording': (0.0, 26.2),
            'S2 v3b render': (28.6, 53.2),
            'S3 v5 render': (56.7, 80.1)}
    for nm, (t0, t1) in segs.items():
        report(nm, mix[int(t0 * sr):int(t1 * sr)], sr)


if __name__ == '__main__':
    main()
