# -*- coding: utf-8 -*-
"""identify.py - which MIDI produced each of the three segments?

Chroma ignores timbre, so it survives a different synth/soundfont.  Each
candidate MIDI is rendered with render_wav's own additive tone, then the two
chromagrams are compared with a lag search.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import sys

import numpy as np
import wave

sys.path.insert(0, _PROJ)
import render_wav as rw

SR = 44100
WIN = 8192
HOP = 2205          # 50 ms


def rd(p):
    w = wave.open(p, 'rb')
    n = w.getnframes()
    ch = w.getnchannels()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., w.getframerate()


def chroma(x, sr, fmin=60.0, fmax=3500.0):
    win, hop = WIN, HOP
    n = 1 + (x.size - win) // hop
    w = np.hanning(win)
    fr = np.fft.rfftfreq(win, 1 / sr)
    sel = (fr >= fmin) & (fr <= fmax)
    midi = 69 + 12 * np.log2(np.maximum(fr[sel], 1e-9) / 440.0)
    pc = np.mod(np.round(midi).astype(int), 12)
    out = np.zeros((n, 12))
    for i in range(n):
        seg = x[i * hop: i * hop + win].astype(np.float64)
        mag = np.abs(np.fft.rfft(seg * w))[sel]
        np.add.at(out[i], pc, mag ** 2)
    out = np.sqrt(out)
    nrm = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(nrm, 1e-12)


def best_align(cs, cc, maxlag_frames=40):
    L = cc.shape[0]
    best = (-9, 0)
    for lag in range(-maxlag_frames, maxlag_frames + 1):
        s0 = lag
        if s0 < 0:
            a = cs[:L + s0]
            b = cc[-s0:]
        else:
            a = cs[s0:s0 + L]
            b = cc
        n = min(len(a), len(b))
        if n < 50:
            continue
        v = float((a[:n] * b[:n]).sum(1).mean())
        if v > best[0]:
            best = (v, lag)
    return best


def main():
    mix, sr = rd(_os.path.join(_DATA, "abc_orig_v3b_v5.wav"))
    segs = {'S1': (0.0, 26.2), 'S2': (28.6, 53.2), 'S3': (56.7, 80.1)}

    cands = {
        'v3b': _os.path.join(_DATA, "1m34-2m03transcription_rhythm_v3b.mid"),
        'v5': _os.path.join(_DATA, "1m34-2m03transcription_rhythm_v5.mid"),
    }
    cmaps = {}
    for name, mid in cands.items():
        notes, total = rw.midi_to_events(mid)
        buf = rw.render(notes, total)
        cmaps[name] = chroma(buf, SR)
        print(f'{name}: {len(notes)} notes, {total:.2f}s -> '
              f'{cmaps[name].shape[0]} frames')

    for nm, (t0, t1) in segs.items():
        A = mix[int(t0 * sr):int(t1 * sr)]
        cs = chroma(A, sr)
        print(f'\n{nm}  {t1 - t0:.2f}s  {cs.shape[0]} frames')
        for name, cc in cmaps.items():
            v, lag = best_align(cs, cc)
            print(f'   vs {name:4s}: sim {v:.4f}  lag {lag * HOP / sr * 1000:+7.1f} ms')


if __name__ == '__main__':
    main()
