# -*- coding: utf-8 -*-
"""basscheck.py - settle exactly which notes differ between the two MIDIs."""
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
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def pn(p):
    return f'{NAMES[p % 12]}{p // 12 - 1}'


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


def key(n):
    return (round(n[0] * 1000), round(n[1] * 1000), n[2])


def main():
    a = notes_of(V3B)
    b = notes_of(V5)
    ka = {key(n) for n in a}
    kb = {key(n) for n in b}
    only_a = sorted(ka - kb)
    only_b = sorted(kb - ka)
    print(f'v3b {len(a)} notes, v5 {len(b)} notes, '
          f'shared exact {len(ka & kb)}, only v3b {len(only_a)}, only v5 {len(only_b)}')

    print('\n--- notes only in v3b (removed by v5) ---')
    for t, e, p in only_a:
        slot = (t / 1000 - T0) / P
        print(f'   {t / 1000:7.3f}s  {pn(p):3s}  len {e - t:5d} ms  slot {slot:6.2f}')
    print('\n--- notes only in v5 (added) ---')
    for t, e, p in only_b:
        slot = (t / 1000 - T0) / P
        print(f'   {t / 1000:7.3f}s  {pn(p):3s}  len {e - t:5d} ms  slot {slot:6.2f}')

    # the low notes: are they identical?
    lo_a = sorted([key(n) for n in a if n[2] < 67])
    lo_b = sorted([key(n) for n in b if n[2] < 67])
    print(f'\nnotes below G4: v3b {len(lo_a)}, v5 {len(lo_b)}, '
          f'identical set: {lo_a == lo_b}')
    if lo_a != lo_b:
        print('  only v3b: ' + ', '.join(f'{t / 1000:.3f}/{pn(p)}' for t, e, p in sorted(set(lo_a) - set(lo_b))))
        print('  only v5 : ' + ', '.join(f'{t / 1000:.3f}/{pn(p)}' for t, e, p in sorted(set(lo_b) - set(lo_a))))


if __name__ == '__main__':
    main()
