# -*- coding: utf-8 -*-
"""harmonic2.py - is the v3b reading harmonically plausible, and v5's not?

For every melody note, look at the bass note sounding at that moment and score
the interval.  Then look at the two spots the two readings disagree about most:
the phrase-opening A5 and the leading tone B4.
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
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
# roughness by interval class
ROUGH = {0: 0.0, 1: 3.0, 2: 2.0, 3: 0.2, 4: 0.2, 5: 0.5, 6: 1.2,
         7: 0.0, 8: 0.2, 9: 0.2, 10: 2.0, 11: 3.0}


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

    # the bass sounding at a given time
    def bass_at(t):
        cur = None
        for bo, bf, bp in b3:
            if bo <= t + 0.02:
                cur = bp
        return cur

    print('the A5 motif: v3b puts A5 at 1.42, 7.22, 13.04, 18.61')
    print('              v5  puts A5 at 1.21, 7.01, 12.82, 18.38')
    for nm, mel in (('v3b', m3), ('v5 ', m5)):
        a5 = [(o, f) for o, f, p in mel if p == 81]
        print(f'  {nm}: ' + '  '.join(
            f'{o:.2f}s ({bass_at(o) % 12} root)' for o, f in a5))
    print('  -> A5 is a chord tone over Dm and F, but a non-chord tone over C')
    print('     and G.  Both files place it on the same harmonic slot, so the')
    print('     A5 itself is not the disagreement.')

    print('\nthe leading tone B4 (v5) vs A4 (v3b):')
    for nm, mel in (('v3b', m3), ('v5 ', m5)):
        b4 = [(o, f) for o, f, p in mel if p == 71]
        print(f'  {nm}: B4 at ' + (', '.join(f'{o:.2f}s' for o, f in b4) or 'nowhere'))
    print('  v3b has no B4 at all; v5 adds three.  B4 over an Em bass is the')
    print('  fifth, so it is consonant, but B4 is the leading tone of C major')
    print('  and it is left unresolved -- it never goes to C.')

    print('\nchord-tone rate, measured against the sounding bass:')
    for nm, mel in (('v3b', m3), ('v5 ', m5)):
        ct = 0
        tot = 0
        for o, f, p in mel:
            bp = bass_at(o)
            if bp is None:
                continue
            root = bp % 12
            # diatonic triad on that root
            if root in (0, 5, 7):          # C F G major
                tones = {root, (root + 4) % 12, (root + 7) % 12}
            else:                          # Dm Em Am Bdim
                tones = {root, (root + 3) % 12, (root + 7) % 12}
            tot += 1
            if p % 12 in tones:
                ct += 1
        print(f'  {nm}: {ct}/{tot} ({100 * ct / tot:.0f}%)')

    print('\nroughness against the sounding bass (lower = smoother):')
    for nm, mel in (('v3b', m3), ('v5 ', m5)):
        vals = []
        for o, f, p in mel:
            bp = bass_at(o)
            if bp is None:
                continue
            vals.append(ROUGH.get(abs(p - bp) % 12, 1.0))
        vals = np.array(vals)
        print(f'  {nm}: mean {vals.mean():.2f}  harsh(>1.5) {int((vals > 1.5).sum())}'
              f'/{len(vals)}')

    print('\nmelodic shape: how many times does the line change direction?')
    for nm, mel in (('v3b', m3), ('v5 ', m5)):
        ps = [p for o, f, p in mel]
        iv = np.diff(ps)
        signs = np.sign(iv)
        signs = signs[signs != 0]
        turns = int((np.diff(signs) != 0).sum())
        print(f'  {nm}: {turns} turns in {len(signs)} moves '
              f'({100 * turns / max(len(signs) - 1, 1):.0f}% of moves reverse)')
        # repeated-note and stepwise stats on the *pitch sequence*
        print(f'       steps {int((np.abs(iv) <= 2).sum())}/{len(iv)}, '
              f'leaps {int((np.abs(iv) >= 5).sum())}/{len(iv)}, '
              f'largest {int(np.abs(iv).max())}')


if __name__ == '__main__':
    main()
