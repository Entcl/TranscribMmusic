# -*- coding: utf-8 -*-
"""verify_base2.py - waveform (not envelope) alignment of S1 against song48k.

Resample the song by simple linear interpolation to 44.1 kHz and cross-correlate
the actual samples.  This pins the offset to a fraction of a millisecond.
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
SONG = _os.path.join(_DATA, "song48k.f32")


def rd(p):
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def main():
    mix, srm = rd(MIX)
    s1 = mix[:int(26.2 * srm)]
    song = np.fromfile(SONG, dtype='<f4').astype(np.float32)

    # resample the song to 44.1 kHz
    n_out = int(len(song) * srm / 48000) + 2
    idx = np.arange(n_out) * 48000.0 / srm
    song44 = np.interp(idx, np.arange(len(song)), song).astype(np.float32)

    seg = s1[:int(8.0 * srm)]
    seg = seg - seg.mean()
    sn = np.linalg.norm(seg)

    best = (-2, 0.0)
    for base in np.arange(90.0, 100.0, 0.02):
        i = int(base * srm)
        if i + len(seg) > len(song44):
            continue
        ref = song44[i:i + len(seg)]
        ref = ref - ref.mean()
        v = float(np.dot(ref, seg) / (np.linalg.norm(ref) * sn + 1e-12))
        if v > best[0]:
            best = (v, base)
    print(f'coarse best: base {best[1]:.3f} s  NCC {best[0]:.6f}')

    fine = best[1]
    best2 = (-2, 0.0)
    for base in np.arange(fine - 0.05, fine + 0.05, 0.0002):
        i = int(round(base * srm))
        if i < 0 or i + len(seg) > len(song44):
            continue
        ref = song44[i:i + len(seg)]
        ref = ref - ref.mean()
        v = float(np.dot(ref, seg) / (np.linalg.norm(ref) * sn + 1e-12))
        if v > best2[0]:
            best2 = (v, base)
    print(f'fine best  : base {best2[1]:.4f} s  NCC {best2[0]:.6f}')

    print('\nNCC at the candidate constants:')
    for base in (94.0, 96.0, best2[1]):
        i = int(round(base * srm))
        if i + len(seg) > len(song44):
            continue
        ref = song44[i:i + len(seg)]
        ref = ref - ref.mean()
        v = float(np.dot(ref, seg) / (np.linalg.norm(ref) * sn + 1e-12))
        print(f'   base {base:8.4f} s  NCC {v:+.6f}')


if __name__ == '__main__':
    main()
