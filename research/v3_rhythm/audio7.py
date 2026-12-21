# -*- coding: utf-8 -*-
"""audio7.py - the audio-level verdict on the hybrid.

Renders are compared with the recording using the same onset and chroma
measures that produced the original analysis, so v7 can be placed on the same
scale as v3b and v5.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import sys
import wave

import numpy as np

ONE = _DATA
MIX = ONE + r'\abc_orig_v3b_v5.wav'
R3 = ONE + r'\1m34-2m03transcription_rhythm_v3b.wav'
R5 = ONE + r'\1m34-2m03transcription_rhythm_v5.wav'
R7 = ONE + r'\1m34-2m03transcription_hybrid_v7.wav'
SR = 44100
NFFT = 2048
HOP = 128
WIN = 8192


def rd(p):
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def flux(x, f0, f1):
    n = 1 + (len(x) - NFFT) // HOP
    w = np.hanning(NFFT)
    fr = np.fft.rfftfreq(NFFT, 1 / SR)
    sel = (fr >= f0) & (fr <= f1)
    prev = None
    out = np.zeros(n)
    for i in range(n):
        mag = np.abs(np.fft.rfft(x[i * HOP:i * HOP + NFFT] * w))[sel]
        if prev is not None:
            out[i] = float(np.maximum(mag - prev, 0).sum())
        prev = mag
    return out


def onsets(env, ratio=0.10, gap_s=0.09):
    thr = env.max() * ratio
    fps = SR / HOP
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


def chroma(x):
    n = 1 + (len(x) - WIN) // HOP
    w = np.hanning(WIN)
    fr = np.fft.rfftfreq(WIN, 1 / SR)
    ok = (fr >= 65) & (fr <= 2000)
    f = fr[ok]
    pc = np.mod(np.round(69 + 12 * np.log2(np.maximum(f, 1e-9) / 440.0)).astype(int), 12)
    out = np.zeros((n, 12), dtype=np.float32)
    for i in range(n):
        sp = np.abs(np.fft.rfft(x[i * HOP:i * HOP + WIN] * w))[ok]
        for k in range(12):
            m = pc == k
            if m.any():
                out[i, k] = float(np.sqrt((sp[m] ** 2).sum()))
        v = np.linalg.norm(out[i])
        if v > 0:
            out[i] /= v
    return out


def sim(a, b):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    return float(np.mean((a * b).sum(axis=1)
                         / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)))


def main():
    mix, _ = rd(MIX)
    s1 = mix[:int(26.2 * SR)]
    rec_mel = onsets(flux(s1, 400, 1600))
    rec_bas = onsets(flux(s1, 55, 220))
    c1 = chroma(s1)
    print(f'recording: {len(rec_mel)} melody attacks, {len(rec_bas)} bass attacks')

    print(f"\n{'':<6} {'mel att':>8} {'bass att':>9} {'chroma':>7} "
          f"{'onset->att med':>15} {'sd':>6} {'<=15ms':>7} {'cov20':>6}")
    for tag, path in (('v3b', R3), ('v5', R5), ('v7', R7)):
        x, _ = rd(path)
        om = onsets(flux(x, 400, 1600))
        ob = onsets(flux(x, 55, 220))
        c = chroma(x)
        # match each notated onset to the nearest recording attack
        d = []
        for o in om:
            if len(rec_mel):
                d.append(float(rec_mel[np.argmin(np.abs(rec_mel - o))] - o))
        d = np.array(d) * 1000 if d else np.array([0.0])
        cov = sum(1 for a in rec_mel if len(om) and np.abs(om - a).min() <= 0.020)
        print(f'{tag:<6} {len(om):8d} {len(ob):9d} {sim(c1, c):7.4f} '
              f'{np.median(d):+15.1f} {d.std():6.1f} '
              f'{100 * (np.abs(d) <= 15).mean():6.0f}% {cov:5d}/{len(rec_mel)}')


if __name__ == '__main__':
    main()
