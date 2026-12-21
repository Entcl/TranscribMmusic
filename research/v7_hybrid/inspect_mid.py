# -*- coding: utf-8 -*-
"""inspect_mid.py - headers, tempo, tracks of the two source MIDIs."""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import mido

ONE = _DATA
for name in ('1m34-2m03transcription_rhythm_v3b.mid',
             '1m34-2m03transcription_rhythm_v5.mid'):
    p = ONE + '\\' + name
    m = mido.MidiFile(p)
    print(name)
    print('  type', m.type, ' ticks_per_beat', m.ticks_per_beat,
          ' length', round(m.length, 4))
    for i, tr in enumerate(m.tracks):
        print('   track', i, 'name=', repr(tr.name), 'msgs', len(tr))
    tempos = [msg.tempo for msg in m if msg.type == 'set_tempo']
    print('   tempos', tempos, '-> bpm',
          [round(60e6 / t, 4) for t in tempos])
    for msg in m.tracks[0][:8]:
        print('   ', msg)
    print()
