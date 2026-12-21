# -*- coding: utf-8 -*-
"""align3.py - align each render against the recording using CHROMA.

S2 and S3 in the mix are slices of the v3b and v5 renders.  Comparing each of
them with S1 (the recording) gives the offset directly, and chroma makes the lag
unambiguous because the pitch content changes from note to note.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import wave

import numpy as np

ONE = _DATA
MIX = ONE + r'\abc_orig_v3b_v5.wav'
S2 = ONE + r'\1m34-2m03transcription_rhythm_v3b.wav'
S3 = ONE + r'\1m34-2m03transcription_rhythm_v5.wav'
SR = 44100
WIN = 8192
HOP = 1102          # 25 ms


def rd(p):
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def chroma(x, sr):
    n = 1 + (len(x) - WIN) // HOP
    w = np.hanning(WIN)
    fr = np.fft.rfftfreq(WIN, 1 / sr)
    ok = (fr >= 65) & (fr <= 2000)
    f = fr[ok]
    midi = 69 + 12 * np.log2(np.maximum(f, 1e-9) / 440.0)
    pc = np.mod(np.round(midi).astype(int), 12)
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


def ncc_lag(a, b, max_lag_frames):
    """NCC between a (reference, longer) and b (shorter) over lags."""
    best = (-2, 0)
    bn = b - b.mean(axis=0)
    bnorm = np.linalg.norm(bn)
    for lag in range(-max_lag_frames, max_lag_frames + 1):
        s = lag
        e = lag + len(b)
        if s < 0 or e > len(a):
            continue
        an = a[s:e] - a[s:e].mean(axis=0)
        v = float((an * bn).sum() / (np.linalg.norm(an) * bnorm + 1e-12))
        if v > best[0]:
            best = (v, lag)
    return best


def main():
    mix, sr = rd(MIX)
    s1 = mix[:int(26.2 * sr)]
    c1 = chroma(s1, sr)
    print(f'S1 chroma {c1.shape}')

    for tag, path in (('v3b', S2), ('v5', S3)):
        x, sx = rd(path)
        c = chroma(x, sx)
        n = min(len(c), len(c1) - 40)
        c = c[:n]
        v, lag = ncc_lag(c1, c, int(0.60 * sr / HOP))
        print(f'{tag}: render chroma {c.shape}  best lag {lag * HOP / sr * 1000:+7.1f} ms'
              f'  NCC {v:.4f}')
        # top-3 distinct peaks
        vals = []
        for l in range(-int(0.60 * sr / HOP), int(0.60 * sr / HOP) + 1):
            s = l
            e = l + len(c)
            if s < 0 or e > len(c1):
                continue
            an = c1[s:e] - c1[s:e].mean(axis=0)
            bn = c - c.mean(axis=0)
            vals.append((float((an * bn).sum()
                               / (np.linalg.norm(an) * np.linalg.norm(bn) + 1e-12)), l))
        vals.sort(reverse=True)
        shown = []
        for vv, ll in vals:
            if all(abs(ll - p) > 12 for p in shown):
                shown.append(ll)
                print(f'      peak lag {ll * HOP / sr * 1000:+8.1f} ms  NCC {vv:.4f}')
            if len(shown) >= 4:
                break


if __name__ == '__main__':
    main()
