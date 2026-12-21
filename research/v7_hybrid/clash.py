# -*- coding: utf-8 -*-
"""clash.py - sonority of each melody note against the bass sounding under it.

Both files share a byte-identical bass layer, so any difference in consonance
comes from the melody alone.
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
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# interval class -> roughness weight (semitone classes)
ROUGH = {0: 0.0, 1: 3.0, 2: 2.0, 3: 0.3, 4: 0.3, 5: 0.6, 6: 1.5,
         7: 0.0, 8: 0.3, 9: 0.3, 10: 2.0, 11: 3.0}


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


def v5_melody():
    _, bass = split(V3B_MID)
    bset = {(round(o, 4), round(f, 4), p) for o, f, p in bass}
    return sorted([n for n in notes_of(V5_MID)
                   if (round(n[0], 4), round(n[1], 4), n[2]) not in bset])


def main():
    m3, b3 = split(V3B_MID)
    m5 = v5_melody()
    for nm, mel in (('v3b', m3), ('v5 ', m5)):
        rough = []
        simult = 0
        held = 0
        for o, f, p in mel:
            sounding = [bp for bo, bf, bp in b3 if bo <= o + 0.012 and bf > o + 0.012]
            if not sounding:
                continue
            if any(abs(bo - o) <= 0.012 for bo, bf, bp in b3):
                simult += 1
            # lowest sounding bass note is the harmonic floor
            low = min(sounding)
            r = sum(ROUGH.get(abs(p - q) % 12, 1.0) for q in sounding) / len(sounding)
            rough.append(r)
            # does the melody note outlive a bass change? (suspension/resolution)
            for bo, bf, bp in b3:
                if o < bo < f - 0.02:
                    held += 1
                    break
        rough = np.array(rough)
        print(f'{nm}: {len(rough)} melody notes over a bass sonority')
        print(f'   mean roughness {rough.mean():.2f}   '
              f'harsh (>1.5) {int((rough > 1.5).sum())} '
              f'({100 * (rough > 1.5).mean():.0f}%)')
        print(f'   struck together with the bass {simult} '
              f'({100 * simult / len(mel):.0f}%)')
        print(f'   melody note held across a bass change {held}')

    print('\n--- melody pitch set ---')
    for nm, mel in (('v3b', m3), ('v5 ', m5)):
        h = {}
        for o, f, p in mel:
            h[p % 12] = h.get(p % 12, 0) + 1
        print(f'  {nm}: ' + '  '.join(f'{NAMES[i]}:{h[i]}'
                                      for i in range(12) if i in h))
        # which diatonic degrees, in C major
        deg = {'C': '1', 'D': '2', 'E': '3', 'F': '4', 'G': '5', 'A': '6', 'B': '7'}
        print('       degrees: ' + '  '.join(
            f'{deg[NAMES[i]]}:{h[i]}' for i in range(12) if i in h and NAMES[i] in deg))
        outside = [NAMES[i] for i in range(12) if i in h and NAMES[i] not in deg]
        print(f'       non-diatonic: {outside if outside else "none"}')


if __name__ == '__main__':
    main()
