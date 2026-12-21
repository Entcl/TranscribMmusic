# -*- coding: utf-8 -*-
"""align_fine.py - exact time origin of each segment, at 5 ms resolution.

Chroma is used instead of the waveform because the renders use a different
synth than the recording.  A chroma match survives timbre differences.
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

MIX = _os.path.join(_DATA, "abc_orig_v3b_v5.wav")
SR = 44100
WIN = 8192
HOP = 220          # 5 ms
FMIN, FMAX = 65.0, 3200.0


def rd(p):
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def chroma(x, sr):
    n = 1 + max(0, (len(x) - WIN)) // HOP
    w = np.hanning(WIN)
    fr = np.fft.rfftfreq(WIN, 1 / sr)
    sel = (fr >= FMIN) & (fr <= FMAX)
    midi = 69 + 12 * np.log2(np.maximum(fr[sel], 1e-9) / 440.0)
    pc = np.mod(np.round(midi).astype(int), 12)
    out = np.zeros((n, 12), dtype=np.float32)
    for i in range(n):
        seg = x[i * HOP:i * HOP + WIN] * w
        mag = np.abs(np.fft.rfft(seg))[sel]
        np.add.at(out[i], pc, (mag ** 2).astype(np.float32))
    out = np.sqrt(out)
    nrm = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(nrm, 1e-12)


def best_lag(probe, hay, maxlag_frames=100):
    L = probe.shape[0]
    best = (-9.0, 0)
    for lag in range(-maxlag_frames, maxlag_frames + 1):
        if lag >= 0:
            a = hay[lag:lag + L]
            b = probe
        else:
            a = hay[:L + lag]
            b = probe[-lag:]
        n = min(len(a), len(b))
        if n < 200:
            continue
        v = float((a[:n] * b[:n]).sum(1).mean())
        if v > best[0]:
            best = (v, lag)
    return best


def main():
    mix, sr = rd(MIX)
    segs = {'S1': (0.0, 26.2), 'S2': (28.6, 53.2), 'S3': (56.7, 80.1)}
    renders = {}
    for name, mid in (
            ('v3b', _os.path.join(_DATA, "1m34-2m03transcription_rhythm_v3b.mid")),
            ('v5', _os.path.join(_DATA, "1m34-2m03transcription_rhythm_v5.mid"))):
        notes, total = rw.midi_to_events(mid)
        renders[name] = chroma(rw.render(notes, total), SR)

    for nm, (t0, t1) in segs.items():
        cs = chroma(mix[int(t0 * sr):int(t1 * sr)], sr)
        print(f'\n{nm}  {t1 - t0:.2f}s  {cs.shape[0]} frames')
        for name, cc in renders.items():
            v, lag = best_lag(cs, cc)
            print(f'   vs {name:4s}: chroma {v:.4f}  lag {lag * HOP / sr * 1000:+7.1f} ms')


if __name__ == '__main__':
    main()
