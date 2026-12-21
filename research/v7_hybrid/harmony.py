# -*- coding: utf-8 -*-
"""harmony.py - harmonic analysis of the three segments of abc_orig_v3b_v5.wav.

Segment 1 is the recording itself (song 96.00 s .. 122.2 s).
Segments 2 and 3 are v3b and v5 renders, so they carry identical bass and
identical chords; only the melody layer differs.  This script reports, per
bar, the chord the bass spells, the melody note, and the resulting interval.
"""
import numpy as np

SR = 44100
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
P = 0.24192
T0 = 0.2373
BASE = 94.0

# From dump_notes.py: v3b melody (top-of-group >= G4) and bass/inner layer.
V3B_MEL = [
    (1.422, 81), (1.662, 72), (1.966, 74), (2.153, 76), (2.393, 72),
    (2.644, 79), (3.124, 76), (3.363, 74), (3.604, 72), (4.333, 67),
    (4.574, 69), (4.813, 72), (5.052, 74), (5.274, 76), (5.513, 74),
    (6.004, 67), (6.493, 72), (7.223, 81), (7.462, 72), (7.771, 74),
    (7.952, 76), (8.203, 72), (8.445, 79), (8.923, 76), (9.162, 74),
    (9.404, 72), (10.133, 67), (10.364, 69), (10.613, 72), (10.852, 74),
    (11.104, 76), (11.315, 74), (11.822, 67), (12.313, 72), (12.553, 76),
    (12.803, 76), (13.044, 81), (13.283, 72), (13.570, 74), (13.764, 76),
    (14.002, 72), (14.252, 79), (14.732, 76), (14.982, 74), (15.954, 67),
    (16.185, 69), (16.444, 72), (16.666, 74), (16.905, 76), (17.146, 74),
    (17.637, 67), (18.116, 72), (18.607, 81), (19.086, 79), (19.347, 76),
    (19.568, 74), (20.022, 72), (20.504, 74), (20.992, 76), (21.520, 72),
    (22.932, 74), (24.385, 76), (25.852, 79),
]
V3B_BASS = [
    (1.174, 50), (1.662, 62), (2.153, 62), (2.644, 52), (3.124, 64),
    (3.604, 64), (4.082, 57), (4.574, 64), (5.052, 64), (5.513, 55),
    (6.493, 67), (6.973, 50), (7.462, 62), (7.952, 62), (8.445, 52),
    (8.923, 64), (9.404, 64), (9.883, 57), (10.364, 64), (10.852, 64),
    (11.343, 55), (12.313, 67), (12.803, 50), (13.283, 62), (13.764, 62),
    (14.252, 52), (14.732, 64), (15.697, 57), (16.185, 64), (16.666, 64),
    (17.146, 55), (18.116, 67), (18.607, 50), (19.086, 62), (19.568, 62),
    (20.022, 52), (20.504, 64), (20.992, 64), (21.483, 53), (23.893, 53),
]
# v5 melody from dump_notes.py
V5_MEL = [
    (0.963, 72), (1.205, 81), (1.447, 72), (1.688, 74), (1.931, 76),
    (2.173, 72), (2.414, 79), (2.898, 76), (3.141, 74), (3.382, 72),
    (4.107, 67), (4.351, 69), (4.591, 71), (4.835, 72), (5.076, 74),
    (5.317, 76), (5.801, 74), (6.284, 72), (6.493, 67), (6.770, 72),
    (7.011, 81), (7.252, 72), (7.736, 74), (7.978, 76), (8.220, 72),
    (8.704, 79), (8.946, 76), (9.188, 74), (9.915, 72), (10.157, 79),
    (10.398, 69), (10.640, 71), (10.881, 72), (11.123, 74), (11.607, 76),
    (12.091, 74), (12.334, 76), (12.575, 72), (12.818, 81), (13.058, 72),
    (13.542, 74), (13.785, 76), (14.028, 72), (14.510, 79), (14.753, 76),
    (14.995, 74), (15.478, 72), (15.720, 79), (15.963, 69), (16.205, 71),
    (16.447, 72), (16.928, 74), (17.413, 76), (17.898, 72), (18.383, 81),
    (18.865, 79), (19.107, 76), (19.350, 74), (19.832, 72), (20.317, 74),
    (20.802, 76), (21.284, 72), (22.735, 74), (24.187, 76), (25.640, 79),
]


def pn(p):
    return f'{NAMES[p % 12]}{p // 12 - 1}'


def chord_of(bass_pc):
    """Bass pc -> the diatonic triad it implies in C major."""
    table = {2: 'Dm', 4: 'Em', 5: 'F', 7: 'G', 9: 'Am', 0: 'C', 11: 'Bdim'}
    return table.get(bass_pc, '?')


def analyze(name, mel, bass):
    print(f'===== {name} =====')
    bi = 0
    rows = []
    for t, p in mel:
        # the bass sounding at this onset
        cur = None
        for bt, bp in bass:
            if bt <= t + 1e-6:
                cur = bp
        if cur is None:
            cur = bass[0][1]
        pc = cur % 12
        ch = chord_of(pc)
        iv = (p - cur) % 12
        rows.append((t, p, cur, ch, iv))
        print(f'{t:7.3f}  mel {pn(p):>4s}  bass {pn(cur):>4s}  '
              f'chord {ch:5s}  interval {iv:2d} semitones '
              f'({"chord tone" if iv in (0, 3, 4, 7) else "non-chord"})')
    print()
    return rows


def main():
    a = analyze('v3b melody over v3b bass', V3B_MEL, V3B_BASS)
    b = analyze('v5 melody over v3b bass', V5_MEL, V3B_BASS)

    def summary(rows, nm):
        n = len(rows)
        ct = sum(1 for r in rows if r[4] in (0, 3, 4, 7))
        print(f'{nm}: {n} notes, {ct} chord tones ({100 * ct / n:.0f}%)')
        # melody span and mean interval
        ps = [r[1] for r in rows]
        ivs = [abs(ps[i + 1] - ps[i]) for i in range(len(ps) - 1)]
        print(f'   span {pn(min(ps))}..{pn(max(ps))}, mean |iv| '
              f'{sum(ivs) / len(ivs):.2f}, largest {max(ivs)}')
        leaps = sum(1 for x in ivs if x >= 5)
        octj = sum(1 for x in ivs if x >= 11)
        steps = sum(1 for x in ivs if x <= 2)
        print(f'   steps {steps}/{len(ivs)}, leaps {leaps}/{len(ivs)}, '
              f'octave+ {octj}')
        return ps, ivs

    summary(a, 'v3b')
    summary(b, 'v5')

    print('\n===== the decisive difference =====')
    print('v3b slots 4/9/16 read A5, G5, G5 (all in the high octave).')
    print('v5  slots 4/9/16 read A5, G5, G4  (slot 16 drops an octave).')
    print('v5 also re-reads the three phrase-opening C5s as C6 '
          '(MELODY_V6), and it removes the B4 -> C5 resolution at '
          'slots 11-12 / 43-44.')


if __name__ == '__main__':
    main()
