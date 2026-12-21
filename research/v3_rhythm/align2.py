# -*- coding: utf-8 -*-
"""align2.py - global alignment of each onset train against the recording.

Cross-correlate a 1 ms onset impulse train with the recording's melody-attack
impulse train over lags of +-0.5 s.  This answers "is the whole line early,
late, or one slot out?" without nearest-neighbour confusion.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import sys

import numpy as np

sys.path.insert(0, _PROJ)
import mido

ONE = _DATA
MIX = ONE + r'\abc_orig_v3b_v5.wav'
V3B = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
V5 = ONE + r'\1m34-2m03transcription_rhythm_v5.mid'
MEL_TOP_MIN = 67
P, T0 = 0.24192, 0.2373
NFFT = 2048
HOP = 128
FS = 1000.0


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


def notes_of(path):
    m = mido.MidiFile(path)
    t = 0.0
    op = {}
    out = []
    for msg in m:
        t += msg.time
        if msg.type == 'note_on' and msg.velocity > 0:
            op.setdefault(msg.note, []).append(t)
        elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
            q = op.get(msg.note)
            if q:
                out.append((q.pop(0), t, msg.note))
    return sorted(out)


def split(path):
    groups = {}
    for on, off, p in notes_of(path):
        groups.setdefault(round(on, 4), []).append((on, off, p))
    mel, bass = [], []
    for on in sorted(groups):
        g = sorted(groups[on], key=lambda z: z[2])
        if g[-1][2] >= MEL_TOP_MIN:
            bass.extend(g[:-1])
            mel.append(g[-1])
        else:
            bass.extend(g)
    return sorted(mel), sorted(bass)


def v5_melody():
    _, bass = split(V3B)
    bset = {(round(o, 4), round(f, 4), p) for o, f, p in bass}
    return sorted([n for n in notes_of(V5)
                   if (round(n[0], 4), round(n[1], 4), n[2]) not in bset])


def train(times, dur, sigma=0.004):
    t = np.arange(0, dur, 1 / FS)
    x = np.zeros(len(t))
    for v in times:
        i = int(v * FS)
        if 0 <= i < len(x):
            x[i] = 1.0
    k = np.exp(-0.5 * (np.arange(-int(4 * sigma * FS), int(4 * sigma * FS) + 1)
                       / (sigma * FS)) ** 2)
    return np.convolve(x, k / k.sum(), mode='same')


def main():
    mix, sr = rd(MIX)
    s1 = mix[:int(26.2 * sr)]
    dur = len(s1) / sr
    rec = train(onsets(flux(s1, sr, 400, 1600), sr), dur)
    recb = train(onsets(flux(s1, sr, 55, 220), sr), dur)

    m3, b3 = split(V3B)
    m5, b5 = split(V5)

    print(f'{"train":<16} {"best lag":>10} {"peak":>7} {"lag 0":>7}')
    print('-' * 46)
    for nm, arr, ref in (('v3b melody', [x[0] for x in m3], rec),
                         ('v5 melody', [x[0] for x in m5], rec),
                         ('v3b bass', [x[0] for x in b3], recb),
                         ('v5 bass', [x[0] for x in b5], recb)):
        tr = train(arr, dur)
        best = (-1e9, 0)
        zero = None
        for lag in range(-400, 401):
            v = float(np.dot(np.roll(tr, lag), ref))
            if lag == 0:
                zero = v
            if v > best[0]:
                best = (v, lag)
        print(f'{nm:<16} {best[1]:+8d} ms {best[0]:7.1f} {zero:7.1f}')

    print('\nbest lag near zero only (|lag| <= 60 ms):')
    for nm, arr, ref in (('v3b melody', [x[0] for x in m3], rec),
                         ('v5 melody', [x[0] for x in m5], rec),
                         ('v3b bass', [x[0] for x in b3], recb),
                         ('v5 bass', [x[0] for x in b5], recb)):
        tr = train(arr, dur)
        best = (-1e9, 0)
        for lag in range(-60, 61):
            v = float(np.dot(np.roll(tr, lag), ref))
            if v > best[0]:
                best = (v, lag)
        print(f'  {nm:<16} {best[1]:+5d} ms   peak {best[0]:7.1f}')


if __name__ == '__main__':
    main()
