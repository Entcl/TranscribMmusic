# -*- coding: utf-8 -*-
"""segid.py - confirm what each of the three segments is, robustly.

Uses the RMS envelope (immune to soundfont differences) and cross-correlates it
against the two rendered WAVs that sit next to the MIDI files.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import wave

import numpy as np

MIX = _os.path.join(_DATA, "abc_orig_v3b_v5.wav")
V3BW = _os.path.join(_DATA, "1m34-2m03transcription_rhythm_v3b.wav")
V5W = _os.path.join(_DATA, "1m34-2m03transcription_rhythm_v5.wav")
SONG = _os.path.join(_DATA, "song48k.f32")


def rd(p):
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def env(x, sr, hop_s=0.01):
    hop = int(hop_s * sr)
    k = len(x) // hop
    return np.sqrt((x[:k * hop].reshape(k, hop) ** 2).mean(1))


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def match(probe, hay, maxlag=1.0):
    """Best NCC and lag in frames (10 ms)."""
    m = int(maxlag / 0.01)
    best = (-9.0, 0)
    for lag in range(-m, m + 1):
        if lag >= 0:
            x, y = probe[lag:], hay[:len(hay) - lag]
        else:
            x, y = probe[:len(probe) + lag], hay[-lag:]
        n = min(len(x), len(y))
        if n < 100:
            continue
        v = ncc(x[:n], y[:n])
        if v > best[0]:
            best = (v, lag)
    return best


def main():
    mix, sr = rd(MIX)
    v3b, _ = rd(V3BW)
    v5, _ = rd(V5W)
    e_mix = env(mix, sr)
    e3 = env(v3b, sr)
    e5 = env(v5, sr)
    print(f'mix {len(mix) / sr:.2f}s  v3b.wav {len(v3b) / sr:.2f}s  '
          f'v5.wav {len(v5) / sr:.2f}s')

    segs = {'S1': (0.0, 26.2), 'S2': (28.6, 53.2), 'S3': (56.7, 80.1)}
    for nm, (t0, t1) in segs.items():
        a = int(t0 / 0.01)
        b = int(t1 / 0.01)
        probe = e_mix[a:b]
        # trim the quiet head/tail of the probe so silence cannot fake a match
        keep = probe > probe.max() * 0.02
        i0 = int(np.argmax(keep))
        i1 = len(keep) - int(np.argmax(keep[::-1]))
        probe = probe[i0:i1]
        print(f'\n{nm}  {t1 - t0:.2f}s  active part {i0 * 0.01:.2f}..'
              f'{i1 * 0.01:.2f}s of the segment')
        for name, e in (('v3b.wav', e3), ('v5.wav', e5)):
            v, lag = match(probe, e, 2.0)
            print(f'   vs {name}: env-NCC {v:.4f}  lag {lag * 10:+5d} ms')


if __name__ == '__main__':
    main()
