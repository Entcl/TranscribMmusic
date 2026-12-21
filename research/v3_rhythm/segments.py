# -*- coding: utf-8 -*-
"""segments.py - identify what the three segments of abc_orig_v3b_v5.wav are.

S1 is compared with the source song (melody_v4/song48k.f32) around 94 s, where
chromalocate.py located this excerpt.  S2 and S3 are compared with renders of
v3b and v5 at sample level.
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

W = _HERE
MIX = _os.path.join(_DATA, "abc_orig_v3b_v5.wav")


def rd(p):
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def best_lag(probe, hay, sr, maxlag=1.0):
    """NCC of probe against hay for lags +-maxlag seconds."""
    m = int(maxlag * sr)
    best = (-9.0, 0)
    step = 1
    # coarse then fine
    for lag in range(-m, m + 1, 16):
        i = m + lag
        if i < 0 or i + len(probe) > len(hay):
            continue
        v = ncc(probe, hay[i:i + len(probe)])
        if v > best[0]:
            best = (v, lag)
    c = best[1]
    for lag in range(max(0, c - 16), c + 17):
        i = m + lag
        if i < 0 or i + len(probe) > len(hay):
            continue
        v = ncc(probe, hay[i:i + len(probe)])
        if v > best[0]:
            best = (v, lag)
    return best[0], best[1] / sr


def main():
    mix, sr = rd(MIX)
    segs = {'S1': (0.0, 26.2), 'S2': (28.6, 53.2), 'S3': (56.7, 80.1)}

    song = np.fromfile(W + r'\song48k.f32', dtype='<f4').astype(np.float32)
    # decimate 48k -> 44.1k is awkward; use 48k probes instead
    print(f'song {len(song) / 48000:.2f}s at 48000')

    # resample mix to 48k by linear interpolation
    n48 = int(len(mix) * 48000 / sr)
    idx = np.arange(n48) * (sr / 48000)
    mix48 = np.interp(idx, np.arange(len(mix)), mix).astype(np.float32)

    for nm, (t0, t1) in segs.items():
        A = mix48[int(t0 * 48000):int(t1 * 48000)]
        probe = A[int(0.8 * 48000):int(0.8 * 48000) + int(6 * 48000)]
        c, lag = best_lag(probe, song, 48000, maxlag=3.0)
        print(f'{nm} vs source song: ncc {c:.4f} at song t={lag:.4f}s')

    # sample-level identity against renders
    renders = {}
    for name, mid in (('v3b', _os.path.join(_DATA, "1m34-2m03transcription_rhythm_v3b.mid")),
                      ('v5', _os.path.join(_DATA, "1m34-2m03transcription_rhythm_v5.mid"))):
        notes, total = rw.midi_to_events(mid)
        renders[name] = rw.render(notes, total)
        print(f'render {name}: {len(notes)} notes {total:.2f}s')

    for nm, (t0, t1) in segs.items():
        A = mix[int(t0 * sr):int(t1 * sr)]
        probe = A[int(0.5 * sr):int(0.5 * sr) + int(4 * sr)]
        for name, R in renders.items():
            c, lag = best_lag(probe, R, sr, maxlag=2.0)
            print(f'{nm} vs render {name}: ncc {c:.4f} at {lag * 1000:+.1f} ms')


if __name__ == '__main__':
    main()
