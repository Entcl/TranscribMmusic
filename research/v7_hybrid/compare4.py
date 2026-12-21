# -*- coding: utf-8 -*-
"""compare4.py - build the four-segment listening file and measure it.

S1 original recording | S2 v3b | S3 v5 | S4 hybrid v7

Same layout and 1 s gaps as the file the user already has, so the new segment
drops straight into the same listening habit.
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
OUT = ONE + r'\abc_orig_v3b_v5_v7.wav'
SR = 44100
GAP = 1.0


def rd(p):
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def main():
    mix, sr = rd(MIX)
    assert sr == SR
    s1 = mix[:int(26.2 * SR)]
    s2 = mix[int(28.57 * SR):int(53.17 * SR)]
    s3 = mix[int(56.62 * SR):int(80.02 * SR)]
    v7, _ = rd(ONE + r'\1m34-2m03transcription_hybrid_v7.wav')

    print(f'S1 {len(s1) / SR:6.3f}s  S2 {len(s2) / SR:6.3f}s  '
          f'S3 {len(s3) / SR:6.3f}s  S4 {len(v7) / SR:6.3f}s')

    gap = np.zeros(int(GAP * SR), dtype=np.float32)
    parts = [s1, gap, s2, gap, s3, gap, v7]
    out = np.concatenate(parts)
    peak = float(np.abs(out).max())
    print(f'peak before normalisation {peak:.4f}')
    out = out / peak * 0.92

    pcm = np.clip(out * 32767, -32768, 32767).astype(np.int16)
    st = np.repeat(pcm[:, None], 2, axis=1)
    w = wave.open(OUT, 'wb')
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(st.tobytes())
    w.close()
    print(f'wrote {OUT}  {len(out) / SR:.3f}s  {len(st.tobytes())} bytes')

    bounds = []
    t = 0.0
    for i, p in enumerate(parts):
        bounds.append((t, t + len(p) / SR))
        t += len(p) / SR
    names = ['S1 original', 'gap', 'S2 v3b', 'gap', 'S3 v5', 'gap', 'S4 hybrid v7']
    for n, (a, b) in zip(names, bounds):
        if n != 'gap':
            print(f'  {n:14s} {a:7.3f} - {b:7.3f} s')


if __name__ == '__main__':
    main()
