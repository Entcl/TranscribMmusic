# -*- coding: utf-8 -*-
"""phase2.py - the phase relationship, exactly, from the MIDI data.

v5's melody was placed on the 0.24192 s grid (t = T0 + k*P).
v5's bass is copied byte-identically from v3b.
So the question is: what is v3b's own timeline relative to that grid?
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
V3B_MID = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
V5_MID = ONE + r'\1m34-2m03transcription_rhythm_v5.mid'
MEL_TOP_MIN = 67
P, T0 = 0.24192, 0.2373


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


def phase_report(name, times):
    ph = np.mod(np.array(times) - T0, P)
    ph = np.minimum(ph, P - ph) * 1000
    print(f'  {name:22s} n={len(times):3d}  median {np.median(ph):5.1f} ms  '
          f'mean {ph.mean():5.1f} ms  <=10ms {100 * (ph <= 10).mean():4.0f}%')
    # signed phase (which side of the grid)
    s = np.mod(np.array(times) - T0, P) * 1000
    print(f'  {"":22s} signed: median {np.median(s):6.1f} ms '
          f'(0 = exactly on a grid point)')


def main():
    m3, b3 = split(V3B_MID)
    m5, b5 = split(V5_MID)
    print('phase of each layer relative to the 0.24192 s grid (T0 = 0.2373):')
    phase_report('v3b melody', [x[0] for x in m3])
    phase_report('v3b bass', [x[0] for x in b3])
    phase_report('v5  melody', [x[0] for x in m5])
    phase_report('v5  bass', [x[0] for x in b5])

    print('\nis v5 bass == v3b bass ?')
    same = all(abs(a[0] - b[0]) < 1e-6 and a[2] == b[2] and abs(a[1] - b[1]) < 1e-6
               for a, b in zip(b3, b5))
    print(f'  {same}  ({len(b3)} vs {len(b5)} notes)')

    print('\nmelody-bass coincidence inside each file (|dt| <= 12 ms):')
    for nm, mel, bass in (('v3b', m3, b3), ('v5', m5, b5)):
        bon = np.array([x[0] for x in bass])
        d = np.array([(o - bon[np.argmin(np.abs(bon - o))]) * 1000
                      for o, f, p in mel])
        print(f'  {nm}: {int((np.abs(d) <= 12).sum())}/{len(d)} together;  '
              f'median {np.median(d):+7.1f} ms;  '
              f'notes 100-300 ms early: {int(((d < -100) & (d > -300)).sum())}')

    print('\nv3b melody onsets minus v5 melody onsets, for the notes they share:')
    # the shared backbone: same pitch at nearly the same time
    pairs = []
    for on3, off3, p3 in m3:
        best = None
        for on5, off5, p5 in m5:
            if p5 != p3:
                continue
            dd = abs(on5 - on3)
            if best is None or dd < best[0]:
                best = (dd, on5)
        if best and best[0] < 0.30:
            pairs.append((on3, best[1], best[0]))
    dd = np.array([(b - a) * 1000 for a, b, _ in pairs])
    print(f'  {len(pairs)} matched notes, v5 - v3b: median {np.median(dd):+7.1f} ms  '
          f'mean {dd.mean():+7.1f} ms  sd {dd.std():5.1f}')


if __name__ == '__main__':
    main()
