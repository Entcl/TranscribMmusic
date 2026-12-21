# -*- coding: utf-8 -*-
"""s1_ident.py - what is segment 1?  Search the source song widely."""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import numpy as np

W = _HERE
MIX = _os.path.join(_DATA, "abc_orig_v3b_v5.wav")
SR = 44100


def rd(p):
    import wave
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / (d + 1e-12))


def main():
    mix, sr = rd(MIX)
    n48 = int(len(mix) * 48000 / sr)
    idx = np.arange(n48) * (sr / 48000)
    mix48 = np.interp(idx, np.arange(len(mix)), mix).astype(np.float32)
    song = np.fromfile(W + r'\song48k.f32', dtype='<f4').astype(np.float32)
    print(f'song {len(song) / 48000:.1f}s, mix48 {len(mix48) / 48000:.1f}s')

    # S1 probe: 2..6 s
    probe = mix48[int(2.0 * 48000):int(6.0 * 48000)]
    scores = []
    for t in np.arange(80.0, 110.0, 0.05):
        i = int(t * 48000)
        if i + len(probe) > len(song):
            break
        scores.append((ncc(probe, song[i:i + len(probe)]), t))
    scores.sort(reverse=True)
    print('S1 vs song, best offsets:')
    for v, t in scores[:6]:
        print(f'   song t={t:8.2f}s   ncc {v:.4f}')

    # also global search, coarse
    best = (-9, 0)
    for t in np.arange(0.0, len(song) / 48000 - 4.1, 0.25):
        i = int(t * 48000)
        v = ncc(probe, song[i:i + len(probe)])
        if v > best[0]:
            best = (v, t)
    print(f'\nglobal best: song t={best[1]:.2f}s ncc {best[0]:.4f}')

    # refine
    b = best[1]
    best2 = (-9, 0)
    for t in np.arange(max(0, b - 0.3), b + 0.3, 0.002):
        i = int(t * 48000)
        v = ncc(probe, song[i:i + len(probe)])
        if v > best2[0]:
            best2 = (v, t)
    print(f'refined: song t={best2[1]:.4f}s ncc {best2[0]:.4f}')


if __name__ == '__main__':
    main()
