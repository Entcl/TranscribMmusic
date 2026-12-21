# -*- coding: utf-8 -*-
"""dbg2.py - why the note lookup failed, and why the duration is absurd."""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import sys

import mido

ONE = _DATA
V3B = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
V7 = ONE + r'\1m34-2m03transcription_hybrid_v7.mid'

for tag, path in (('v3b', V3B), ('v7', V7)):
    m = mido.MidiFile(path)
    print(f'--- {tag}: type {m.type} tpb {m.ticks_per_beat} '
          f'tracks {len(m.tracks)}')
    for ti, tr in enumerate(m.tracks):
        t = 0.0
        ons = []
        last = 0.0
        for msg in tr:
            t += msg.time
            last = t
            if msg.type == 'note_on' and msg.velocity > 0:
                ons.append((t, msg.note, msg.velocity))
        print(f'  track {ti}: {len(tr)} msgs, end {last:.4f} s, '
              f'{len(ons)} note_ons')
        for t, n, v in ons:
            if 10.4 <= t <= 10.9 or 13.6 <= t <= 13.9:
                print(f'     on {t:8.4f}  note {n:3d}  vel {v}')
