# -*- coding: utf-8 -*-
"""verify_base.py - settle, by measurement, where S1 of the mix starts in song48k.

Everything downstream (pitch tests, slot tests) depends on this constant, and two
different values were in play (94.0 and 96.0).  Correlate onset envelopes.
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
NFFT = 2048


def rd(p):
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def env(x, sr, hop_s=0.005, lo=200.0, hi=3000.0):
    hop = max(1, int(round(hop_s * sr)))
    w = np.hanning(NFFT)
    fr = np.fft.rfftfreq(NFFT, 1 / sr)
    sel = (fr >= lo) & (fr <= hi)
    n = 1 + (len(x) - NFFT) // hop
    out = np.zeros(n)
    prev = None
    for i in range(n):
        mag = np.abs(np.fft.rfft(x[i * hop:i * hop + NFFT] * w))[sel]
        if prev is not None:
            out[i] = float(np.maximum(mag - prev, 0).sum())
        prev = mag
    return out


def main():
    mix, srm = rd(MIX)
    s1 = mix[:int(26.2 * srm)]
    song = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    srs = 48000
    print(f'mix {len(mix) / srm:.3f} s @ {srm}   song {len(song) / srs:.3f} s @ {srs}')

    em = env(s1, srm)
    es = env(song, srs)
    print(f'envelopes: mix {len(em)} frames, song {len(es)} frames '
          f'(hop 5 ms at each rate)')

    em = em - em.mean()
    es = es - es.mean()
    c = np.correlate(es, em, mode='valid')          # c[i] = sum es[i+n]*em[n]
    norm = np.sqrt(np.convolve(es ** 2, np.ones(len(em)), 'valid')) * np.linalg.norm(em)
    ncc = c / np.maximum(norm, 1e-12)
    lag = np.argmax(ncc) * 0.005
    print(f'\nbest lag {lag:.3f} s   NCC {ncc.max():.4f}')
    # top 5 peaks
    order = np.argsort(-ncc)[:5]
    for i in sorted(order):
        print(f'   lag {i * 0.005:8.3f} s   NCC {ncc[i]:.4f}')

    # parabolic refinement around the peak
    i0 = int(np.argmax(ncc))
    if 0 < i0 < len(ncc) - 1:
        y0, y1, y2 = ncc[i0 - 1], ncc[i0], ncc[i0 + 1]
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        print(f'   refined lag {(i0 + d) * 0.005:.4f} s')

    print('\ncheck: NCC at the two candidate constants')
    for base in (94.0, 96.0):
        i = int(round(base / 0.005))
        if 0 <= i < len(ncc):
            print(f'   base {base:5.1f} s -> frame {i:6d}  NCC {ncc[i]:.4f}')


if __name__ == '__main__':
    main()
