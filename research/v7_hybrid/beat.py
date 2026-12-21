# -*- coding: utf-8 -*-
"""beat.py - is the melody on the same beat as the bass?

The bass layer is identical in both files, so it defines the beat.  For each
melody onset, measure its distance to the nearest bass onset, and also to the
bass's own 0.48384 s pulse grid.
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
BEAT = 0.48384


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
    bon = np.array(sorted(b[0] for b in b3))
    # the bass pulse: its median inter-onset interval
    print(f'bass onsets {len(bon)}, median interval '
          f'{np.median(np.diff(bon)) * 1000:.1f} ms')
    t0b = bon[0]

    for nm, mel in (('v3b', m3), ('v5 ', m5)):
        ons = np.array([x[0] for x in mel])
        # distance to nearest bass onset
        d = np.array([(o - bon[np.argmin(np.abs(bon - o))]) * 1000 for o in ons])
        # distance to the bass pulse grid (phase = first bass onset)
        ph = np.mod(ons - t0b, BEAT)
        ph = np.minimum(ph, BEAT - ph) * 1000
        print(f'\n  {nm} melody onsets {len(ons)}')
        print(f'    to nearest bass onset: |d|<=15ms {100 * (np.abs(d) <= 15).mean():5.1f}%'
              f'   <=30ms {100 * (np.abs(d) <= 30).mean():5.1f}%'
              f'   <=60ms {100 * (np.abs(d) <= 60).mean():5.1f}%')
        print(f'    to bass pulse grid   : |d|<=15ms {100 * (ph <= 15).mean():5.1f}%'
              f'   <=30ms {100 * (ph <= 30).mean():5.1f}%'
              f'   median {np.median(ph):5.1f} ms')
        print(f'    on-beat (<=30ms) {int((ph <= 30).sum())}/{len(ph)}, '
              f'off-beat (>90ms) {int((ph > 90).sum())}/{len(ph)}')

    # how much of the melody layer is silent
    for nm, mel in (('v3b', m3), ('v5 ', m5)):
        t_end = max(x[1] for x in mel)
        t_start = min(x[0] for x in mel)
        cov = np.zeros(int((t_end - t_start) * 1000) + 1, dtype=bool)
        for o, f, _ in mel:
            a = int((o - t_start) * 1000)
            b = int((f - t_start) * 1000)
            cov[a:b] = True
        print(f'\n  {nm} melody layer covers {100 * cov.mean():.0f}% of the phrase')

    # note length histogram
    for nm, mel in (('v3b', m3), ('v5 ', m5)):
        d = np.array([x[1] - x[0] for x in mel]) * 1000
        print(f'\n  {nm} note lengths (ms): '
              f'min {d.min():.0f}  p25 {np.percentile(d, 25):.0f}  '
              f'median {np.median(d):.0f}  p75 {np.percentile(d, 75):.0f}  '
              f'max {d.max():.0f}')
        bins = [(0, 260), (260, 500), (500, 800), (800, 2000)]
        for lo, hi in bins:
            n = int(((d >= lo) & (d < hi)).sum())
            print(f'     {lo:4d}-{hi:4d} ms : {n:3d} {"#" * n}')


if __name__ == '__main__':
    main()
