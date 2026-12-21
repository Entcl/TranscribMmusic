# -*- coding: utf-8 -*-
"""dump_notes.py - dump the note lists of v3b and v5 side by side.

Bass layer = every note that is NOT the top of an onset group >= G4 in v3b.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import mido

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
ONE = _DATA
MEL_TOP_MIN = 67


def pn(p):
    return f"{NAMES[p % 12]}{p // 12 - 1}"


def notes_of(path):
    m = mido.MidiFile(path)
    t = 0.0
    op = {}
    out = []
    for msg in m:
        t += msg.time
        if msg.type == 'note_on' and msg.velocity > 0:
            op.setdefault(msg.note, []).append((t, msg.velocity))
        elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
            q = op.get(msg.note)
            if q:
                on, v = q.pop(0)
                out.append((on, t, msg.note, v))
    return sorted(out)


def split(path):
    notes = notes_of(path)
    groups = {}
    for on, off, p, v in notes:
        groups.setdefault(round(on, 4), []).append((on, off, p, v))
    mel, bass = [], []
    for on in sorted(groups):
        g = sorted(groups[on], key=lambda z: z[2])
        if g[-1][2] >= MEL_TOP_MIN:
            bass.extend(g[:-1])
            mel.append(g[-1])
        else:
            bass.extend(g)
    return mel, bass, notes


def main():
    mv3, bv3, allv3 = split(ONE + r'\1m34-2m03transcription_rhythm_v3b.mid')
    mv5, bv5, allv5 = split(ONE + r'\1m34-2m03transcription_rhythm_v5.mid')
    print(f"v3b: {len(allv3)} notes, melody {len(mv3)}, bass {len(bv3)}")
    print(f"v5 : {len(allv5)} notes, melody {len(mv5)}, bass {len(bv5)}")

    print("\n--- v3b melody (top of group, >=G4) ---")
    for i, (on, off, p, v) in enumerate(mv3):
        print(f"{i:3d}  {on:8.3f} {off:8.3f}  {pn(p):>4s}  vel {v:3d}  "
              f"len {off - on:.3f}")

    print("\n--- v5 melody ---")
    for i, (on, off, p, v) in enumerate(mv5):
        print(f"{i:3d}  {on:8.3f} {off:8.3f}  {pn(p):>4s}  vel {v:3d}  "
              f"len {off - on:.3f}")

    print("\n--- v3b bass/inner ---")
    for i, (on, off, p, v) in enumerate(bv3):
        print(f"{i:3d}  {on:8.3f} {off:8.3f}  {pn(p):>4s}  vel {v:3d}")

    print("\n--- pitch class histogram (whole 25.86 s) ---")
    for name, notes in (("v3b", allv3), ("v5", allv5)):
        h = {}
        for on, off, p, v in notes:
            h[p % 12] = h.get(p % 12, 0) + 1
        print(f"{name}: " + "  ".join(f"{NAMES[i]}:{h.get(i, 0)}"
                                      for i in range(12)))


if __name__ == '__main__':
    main()
