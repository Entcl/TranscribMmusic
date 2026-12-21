# -*- coding: utf-8 -*-
"""renderer_check.py - is v3b.wav the same synth as v5.wav?

If the two segments were rendered by different synths, then "which one I like"
is partly a timbre judgement, not a musical one.  Compare each WAV with a
render_wav.py render of its own MIDI at lag 0.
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

ONE = _DATA


def rd(p):
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def ncc(a, b):
    n = min(len(a), len(b))
    a = a[:n] - a[:n].mean()
    b = b[:n] - b[:n].mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def spec(x, sr):
    seg = x[:int(2.0 * sr)]
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    f = np.fft.rfftfreq(len(seg), 1 / sr)
    # octave-band energy 125..4000 Hz
    edges = [125, 250, 500, 1000, 2000, 4000, 8000]
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (f >= lo) & (f < hi)
        bands.append(float((S[sel] ** 2).sum()))
    tot = sum(bands) + 1e-20
    return [10 * np.log10(b / tot + 1e-12) for b in bands]


def main():
    for tag, wav, mid in (('v3b', ONE + r'\1m34-2m03transcription_rhythm_v3b.wav',
                           ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'),
                          ('v5', ONE + r'\1m34-2m03transcription_rhythm_v5.wav',
                           ONE + r'\1m34-2m03transcription_rhythm_v5.mid')):
        x, sr = rd(wav)
        notes, total = rw.midi_to_events(mid)
        y = rw.render(notes, total, sr=sr)
        c = ncc(x, y)
        print(f'{tag}: wav {len(x) / sr:.3f}s   render {len(y) / sr:.3f}s   '
              f'sample NCC {c:.6f}')
        bx = spec(x, sr)
        by = spec(y, sr)
        print('   octave-band energy, % of 125-8000 Hz:')
        lab = ['125-250', '250-500', '500-1k', '1k-2k', '2k-4k', '4k-8k']
        for l, a, b in zip(lab, bx, by):
            print(f'     {l:9s}  wav {a:6.1f} dB   render {b:6.1f} dB')


if __name__ == '__main__':
    main()
