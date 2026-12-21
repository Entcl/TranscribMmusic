# -*- coding: utf-8 -*-
"""slots2.py - correct musical slot numbering, then the real pitch-diff list.

v3b notates the same musical events about 0.9 slot LATE, so rounding its onset
times to the grid shifts every note one slot forward.  Fit each layer's phase
offset first, then number the notes by that phase.  Only then can the two files
be compared note by note.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import json
import sys

import numpy as np

sys.path.insert(0, _PROJ)
import mido

ONE = _DATA
V3B = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
V5 = ONE + r'\1m34-2m03transcription_rhythm_v5.mid'
OUT = _os.path.join(_HERE, "slots2.json")
P, T0 = 0.24192, 0.2373
MEL_TOP_MIN = 67
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def pn(p):
    return f'{NAMES[int(p) % 12]}{int(p) // 12 - 1}'


def notes_of(path):
    m = mido.MidiFile(path)
    t = 0.0
    op = {}
    out = []
    for msg in m:
        t += msg.time
        if msg.type == 'note_on' and msg.velocity > 0:
            op.setdefault((msg.channel, msg.note), []).append(t)
        elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
            q = op.get((msg.channel, msg.note))
            if q:
                out.append((q.pop(0), t, msg.note, msg.velocity))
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


def fit_phase(times):
    """Phase offset in [0,P) that minimises the quantisation residual."""
    best = (1e9, 0.0)
    for phi in np.arange(0.0, P, 0.0005):
        r = np.mod(np.array(times) - T0 - phi + P / 2, P) - P / 2
        s = float(np.median(np.abs(r)))
        if s < best[0]:
            best = (s, phi)
    # refine
    phi0 = best[1]
    for phi in np.arange(phi0 - 0.002, phi0 + 0.002, 0.00002):
        r = np.mod(np.array(times) - T0 - phi + P / 2, P) - P / 2
        s = float(np.median(np.abs(r)))
        if s < best[0]:
            best = (s, phi)
    return best[1], best[0]


def number(notes, phi):
    out = []
    for on, off, p, v in notes:
        k = int(round((on - T0 - phi) / P))
        out.append({'k': k, 't': on, 'dur': off - on, 'pitch': p, 'vel': v,
                    'resid': (on - T0 - phi - k * P) * 1000})
    return out


def main():
    m3, b3 = split(V3B)
    m5, b5 = split(V5)

    print('layer phase fits (offset from the T0 grid, and residual)')
    ph = {}
    for tag, mel, bas in (('v3b', m3, b3), ('v5', m5, b5)):
        p_m, r_m = fit_phase([x[0] for x in mel])
        p_b, r_b = fit_phase([x[0] for x in bas])
        ph[tag] = {'mel': p_m, 'bass': p_b}
        print(f'  {tag} melody: phase {p_m * 1000:+7.2f} ms  |resid| {r_m:5.1f} ms')
        print(f'  {tag} bass  : phase {p_b * 1000:+7.2f} ms  |resid| {r_b:5.1f} ms')

    n3 = number(m3, ph['v3b']['mel'])
    n5 = number(m5, ph['v5']['mel'])
    d3 = {x['k']: x for x in n3}
    d5 = {x['k']: x for x in n5}
    print(f'\nv3b melody slots {min(d3)}..{max(d3)} ({len(d3)}), '
          f'v5 melody slots {min(d5)}..{max(d5)} ({len(d5)})')

    both = sorted(set(d3) & set(d5))
    only3 = sorted(set(d3) - set(d5))
    only5 = sorted(set(d5) - set(d3))
    same = [k for k in both if d3[k]['pitch'] == d5[k]['pitch']]
    diff = [k for k in both if d3[k]['pitch'] != d5[k]['pitch']]
    print(f'shared slots {len(both)}: identical pitch {len(same)}, '
          f'different {len(diff)}')
    print(f'only v3b {len(only3)}: {only3}')
    print(f'only v5  {len(only5)}: {only5}')

    print('\nslots present in only one file (candidate note deletions/insertions)')
    for k in only3:
        x = d3[k]
        print(f'  v3b only slot {k:4d}  {pn(x["pitch"]):3s} {x["dur"] * 1000:5.0f}ms '
              f'  (v5 has: {pn(d5[k]["pitch"]) if k in d5 else "-"})')
    for k in only5:
        print(f'  v5  only slot {k:4d}  {pn(d5[k]["pitch"]):3s} {d5[k]["dur"] * 1000:5.0f}ms'
              f'  (v3b has: {pn(d3[k]["pitch"]) if k in d3 else "-"})')

    print('\nslots where the pitch differs')
    print(f"{'slot':>5} {'v3b':>4} {'dur3':>6} {'v5':>4} {'dur5':>6} {'semi':>5}")
    for k in diff:
        a, b = d3[k], d5[k]
        print(f'{k:5d} {pn(a["pitch"]):>4} {a["dur"] * 1000:6.0f} '
              f'{pn(b["pitch"]):>4} {b["dur"] * 1000:6.0f} '
              f'{b["pitch"] - a["pitch"]:+5d}')

    # bass comparison
    q3 = {x['k']: x for x in number(b3, ph['v3b']['bass'])}
    q5 = {x['k']: x for x in number(b5, ph['v5']['bass'])}
    print(f'\nbass: v3b {len(q3)} slots, v5 {len(q5)} slots')
    bshared = sorted(set(q3) & set(q5))
    bdiff = [k for k in bshared if q3[k]['pitch'] != q5[k]['pitch']]
    print(f'  shared {len(bshared)}, identical pitch {len(bshared) - len(bdiff)}, '
          f'different {len(bdiff)}')
    for k in bdiff[:20]:
        print(f'    slot {k:4d}  v3b {pn(q3[k]["pitch"]):3s}  v5 {pn(q5[k]["pitch"]):3s}')

    json.dump({'P': P, 'T0': T0, 'phase': ph,
               'v3b_mel': n3, 'v5_mel': n5,
               'v3b_bass': number(b3, ph['v3b']['bass']),
               'v5_bass': number(b5, ph['v5']['bass'])},
              open(OUT, 'w'), indent=1)
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
