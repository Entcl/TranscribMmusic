# -*- coding: utf-8 -*-
"""slots.py - align both melodies to the audio's own slot grid.

v5 was written on the grid t = T0 + k * P.  v3b was transcribed freely, so each
v3b note is assigned to the nearest slot.  Comparing slot by slot is the only
fair way to see what actually changed musically.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import mido

NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
ONE = _DATA
V3B = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
V5 = ONE + r'\1m34-2m03transcription_rhythm_v5.mid'
MEL_TOP_MIN = 67
P = 0.24192
T0 = 0.2373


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
            op.setdefault(msg.note, []).append((t, msg.velocity))
        elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
            q = op.get(msg.note)
            if q:
                on, v = q.pop(0)
                out.append((on, t, msg.note, v))
    return sorted(out)


def split(path):
    groups = {}
    for on, off, p, v in notes_of(path):
        groups.setdefault(round(on, 4), []).append((on, off, p, v))
    mel, bass = [], []
    for on in sorted(groups):
        g = sorted(groups[on], key=lambda z: z[2])
        if g[-1][2] >= MEL_TOP_MIN:
            bass.extend(g[:-1])
            mel.append(g[-1])
        else:
            bass.extend(g)
    return sorted(mel), sorted(bass)


def main():
    m3, b3 = split(V3B)
    m5, b5 = split(V5)

    slot3 = {}
    for on, off, p, v in m3:
        k = round((on - T0) / P)
        slot3.setdefault(k, []).append((on, p))
    slot5 = {}
    for on, off, p, v in m5:
        k = round((on - T0) / P)
        slot5.setdefault(k, []).append((on, p))

    print(f"{'slot':>5} {'t (s)':>7} | {'v3b':>10} | {'v5':>10} | note")
    print('-' * 66)
    allk = sorted(set(slot3) | set(slot5))
    changed = 0
    for k in allk:
        a = slot3.get(k, [])
        b = slot5.get(k, [])
        sa = ' '.join(pn(p) for _, p in a) if a else '-'
        sb = ' '.join(pn(p) for _, p in b) if b else '-'
        t = T0 + k * P
        mark = ''
        if a and b:
            if [p for _, p in a] != [p for _, p in b]:
                mark = 'CHANGED'
                changed += 1
        elif a:
            mark = 'v3b only'
        else:
            mark = 'v5 only'
        print(f'{k:5d} {t:7.3f} | {sa:>10} | {sb:>10} | {mark}')
    print(f'\nslots where both have a note but pitches differ: {changed}')

    # phrase structure of the two lines, slot by slot
    print('\n--- v5 line in slots (from build_v4.MELODY) ---')
    MELODY = [
        (3, 72, 1), (4, 81, 1), (5, 72, 1), (6, 74, 1), (7, 76, 1), (8, 72, 1),
        (9, 79, 1), (11, 76, 1), (12, 74, 1), (13, 72, 1), (16, 79, 1),
        (17, 69, 1), (18, 71, 1), (19, 72, 1), (20, 74, 1), (21, 76, 1),
        (23, 74, 1.2), (25, 72, 1.6),
        (27, 72, 1), (28, 81, 1), (29, 72, 1), (31, 74, 1), (32, 76, 1),
        (33, 72, 1), (35, 79, 1), (36, 76, 1), (37, 74, 1), (40, 72, 1),
        (41, 79, 1), (42, 69, 1), (43, 71, 1), (44, 72, 1), (45, 74, 1),
        (47, 76, 1), (49, 74, 1), (50, 76, 1.4),
        (51, 72, 1), (52, 81, 1), (53, 72, 1), (55, 74, 1), (56, 76, 1),
        (57, 72, 1), (59, 79, 1), (60, 76, 1), (61, 74, 1), (63, 72, 1),
        (64, 79, 1), (65, 69, 1), (66, 71, 1), (67, 72, 1), (69, 74, 1),
        (71, 76, 1), (73, 72, 1.6),
        (75, 81, 1), (77, 79, 1), (78, 76, 1), (79, 74, 1), (81, 72, 1),
        (83, 74, 1), (85, 76, 1.3),
        (87, 72, 1.4), (93, 74, 1.4), (99, 76, 1.4), (105, 79, 2.4),
    ]
    # v5 as written = MELODY_V5: slot 16 -> G4
    v5line = [(k, 67 if k == 16 else p) for k, p, _ in MELODY]
    # v4 (the "clean" reading) has slot 16 = G5
    for nm, line in (('v5 (slot16=G4)', v5line),
                     ('v4 (slot16=G5)', [(k, p) for k, p, _ in MELODY])):
        ps = [p for _, p in line]
        print(f'{nm}: {" ".join(pn(p) for p in ps)}')

    # the three parallel phrases
    print('\n--- the three parallel phrases, slots 3-25 / 27-50 / 51-73 ---')
    for start, end, label in ((3, 25, 'P1'), (27, 50, 'P2'), (51, 73, 'P3')):
        seg = [(k, p) for k, p in v5line if start <= k <= end]
        print(f'{label}: {" ".join(f"{k}:{pn(p)}" for k, p in seg)}')


if __name__ == '__main__':
    main()
