# -*- coding: utf-8 -*-
"""phase3.py - clean, unambiguous phase numbers.

For each layer, report the distance to the nearest 0.24192 s grid point
(T0 + k*P) as a SIGNED value in (-P/2, +P/2], and the histogram.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import sys

import numpy as np

sys.path.insert(0, _PROJ)
import mido

ONE = _DATA
V3B = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
V5 = ONE + r'\1m34-2m03transcription_rhythm_v5.mid'
P, T0 = 0.24192, 0.2373
MEL_TOP_MIN = 67


def notes_of(path):
    m = mido.MidiFile(path)
    t = 0.0
    op = {}
    out = []
    for msg in m:
        t += msg.time
        if msg.type == 'note_on' and msg.velocity > 0:
            op.setdefault(msg.note, []).append(t)
        elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
            q = op.get(msg.note)
            if q:
                out.append((q.pop(0), t, msg.note))
    return sorted(out)


def split(path):
    groups = {}
    for on, off, p in notes_of(path):
        groups.setdefault(round(on, 4), []).append((on, off, p))
    mel, bass = [], []
    for on in sorted(groups):
        g = sorted(groups[on], key=lambda z: z[2])
        if g[-1][2] >= MEL_TOP_MIN:
            bass.extend(g[:-1])
            mel.append(g[-1])
        else:
            bass.extend(g)
    return sorted(mel), sorted(bass)


def signed_phase(times):
    s = (np.array(times) - T0) / P
    s = s - np.round(s)          # in (-0.5, 0.5]
    return s * P * 1000


def report(name, times):
    s = signed_phase(times)
    print(f'  {name:14s} n={len(times):3d}  signed median {np.median(s):+7.1f} ms'
          f'  mean {s.mean():+7.1f}  sd {s.std():5.1f}'
          f'  |s|<=10ms {100 * (np.abs(s) <= 10).mean():4.0f}%'
          f'  |s|<=30ms {100 * (np.abs(s) <= 30).mean():4.0f}%')
    h, e = np.histogram(s, bins=np.arange(-125, 130, 25))
    for c, lo in zip(h, e[:-1]):
        print(f'      {lo:+5.0f}..{lo + 25:+5.0f} ms {c:3d} {"#" * c}')


def main():
    m3, b3 = split(V3B)
    m5, b5 = split(V5)
    print('signed distance to the nearest grid point (T0 + k*P):')
    report('v3b melody', [x[0] for x in m3])
    report('v3b bass', [x[0] for x in b3])
    report('v5 melody', [x[0] for x in m5])
    report('v5 bass', [x[0] for x in b5])

    print('\nrelative phase: melody minus bass, same file (only pairs < 120 ms apart)')
    for nm, mel, bass in (('v3b', m3, b3), ('v5', m5, b5)):
        bon = np.array([x[0] for x in bass])
        d = []
        for o, f, p in mel:
            near = bon[np.abs(bon - o) <= 0.12]
            if near.size:
                d.append((o - near[np.argmin(np.abs(near - o))]) * 1000)
        d = np.array(d)
        print(f'  {nm}: {len(d)}/{len(mel)} melody notes have a bass note within 120 ms;'
              f'  offset median {np.median(d):+7.1f} ms  sd {d.std():5.1f}')

    print('\nphrase structure of the v5 melody (pitch sequence per phrase)')
    seq = [(round((o - T0) / P), p) for o, f, p in m5]
    for lo, hi, tag in ((2, 26, 'phrase 1'), (26, 51, 'phrase 2'), (51, 74, 'phrase 3')):
        s = [(k, p) for k, p in seq if lo <= k < hi]
        print(f'  {tag}: slots {s[0][0]}-{s[-1][0]}  '
              + ' '.join(f'{p}' for k, p in s))
        print(f'           onsets ' + ' '.join(f'{k}' for k, p in s))


if __name__ == '__main__':
    main()
