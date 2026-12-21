# -*- coding: utf-8 -*-
"""metrics.py - the numbers I will quote in the answer.

Density / sustain, melody-vs-bass phase, and per-note pitch accuracy of each
transcription measured against the original recording (S1 of the mix).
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
SONG = _os.path.join(_DATA, "song48k.f32")
SR = 48000
BASE = 94.0
MEL_TOP_MIN = 67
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


def density(mel, name):
    span = mel[-1][1] - mel[0][0]
    total = sum(f - o for o, f, _ in mel)
    print(f'  {name}: span {span:.2f}s  note-seconds {total:.2f}s  '
          f'density {total / span:.2f} voices  '
          f'(silence {100 * (1 - total / span):.0f}%)')


def concurrency(mel, name, step=0.01):
    t0, t1 = mel[0][0], mel[-1][1]
    n = int((t1 - t0) / step)
    c = np.zeros(n)
    for o, f, _ in mel:
        a = int((o - t0) / step)
        b = min(n, int((f - t0) / step))
        c[a:b] += 1
    print(f'  {name}: concurrent melody notes  mean {c.mean():.2f}  '
          f'max {int(c.max())}  silent {100 * (c == 0).mean():.0f}%  '
          f'>=2 notes {100 * (c >= 2).mean():.0f}% of the time')


def phase(mel, bass, name):
    bon = sorted(b[0] for b in bass)
    d = []
    for o, _, _ in mel:
        d.append((o - min(bon, key=lambda b: abs(b - o))) * 1000)
    d = np.array(d)
    # distance to the nearest FOLLOWING bass onset, wrapped to the local beat
    print(f'  {name}: melody-bass offset  mean {d.mean():+6.1f}  '
          f'median {np.median(d):+6.1f}  '
          f'within 12 ms {100 * (np.abs(d) <= 12).mean():.0f}%  '
          f'within 40 ms {100 * (np.abs(d) <= 40).mean():.0f}%')


def salience(x, t, pitch, win=8192, off=0.055):
    f0 = 440.0 * 2 ** ((pitch - 69) / 12.0)
    i = int((t + off) * SR)
    if i < 0 or i + win > len(x):
        return 0.0
    seg = x[i:i + win].astype(np.float64)
    sp = np.abs(np.fft.rfft(seg * np.hanning(win), win * 4))
    fr = np.fft.rfftfreq(win * 4, 1 / SR)
    tot = 0.0
    for k, amp in ((1, 1.0), (2, 0.55), (3, 0.35), (4, 0.2)):
        f = f0 * k
        if f > SR * 0.45:
            break
        sel = np.abs(1200 * np.log2(np.maximum(fr, 1e-9) / f)) < 22
        if sel.any():
            tot += amp * float(sp[sel].max())
    return tot


def pitch_accuracy(mel, x, name, lo=64, hi=88):
    ok = semi = octv = bad = 0
    errs = []
    for o, f, p in mel:
        best = max(range(lo, hi + 1), key=lambda q: salience(x, o, q))
        if best == p:
            ok += 1
        elif abs(best - p) == 12:
            octv += 1
        elif abs(best - p) <= 2:
            semi += 1
        else:
            bad += 1
        errs.append(best - p)
    n = len(mel)
    print(f'  {name}: exact {ok}/{n} ({100 * ok / n:.0f}%)  '
          f'octave off {octv}  within 2 st {semi}  other {bad}')
    errs = np.array(errs)
    print(f'      signed error mean {errs.mean():+.2f} st  '
          f'median {np.median(errs):+.0f}  sd {errs.std():.2f}')


def main():
    x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    m3, b3 = split(V3B_MID)
    m5 = v5_melody()

    print('--- density / sustain ---')
    density(m3, 'v3b')
    density(m5, 'v5 ')
    print()
    concurrency(m3, 'v3b')
    concurrency(m5, 'v5 ')

    print('\n--- melody vs bass phase ---')
    phase(m3, b3, 'v3b')
    phase(m5, b3, 'v5 ')

    print('\n--- pitch accuracy against the recording (E4..E6 search) ---')
    pitch_accuracy(m3, x, 'v3b')
    pitch_accuracy(m5, x, 'v5 ')

    print('\n--- same test, only the 24 slots where they disagree ---')
    DIFF = [(5, 81, 72), (6, 72, 74), (7, 74, 76), (8, 76, 72), (9, 72, 79),
            (12, 76, 74), (13, 74, 72), (17, 67, 69), (18, 69, 71),
            (26, 72, 67), (29, 81, 72), (41, 67, 79), (43, 72, 71),
            (44, 74, 72), (45, 76, 74), (51, 76, 72), (52, 76, 81),
            (53, 81, 72), (65, 67, 69), (66, 69, 71), (69, 76, 74),
            (74, 72, 67), (78, 79, 76), (79, 76, 74)]
    P, T0 = 0.24192, 0.2373
    w3 = w5 = tie = 0
    for k, a, b in DIFF:
        t = BASE + T0 + k * P
        sa, sb = salience(x, t, a), salience(x, t, b)
        if abs(20 * np.log10((sa + 1e-12) / (sb + 1e-12))) < 1.5:
            tie += 1
        elif sa > sb:
            w3 += 1
        else:
            w5 += 1
    print(f'  recording supports v3b {w3}, v5 {w5}, tie {tie}  (of {len(DIFF)})')


if __name__ == '__main__':
    main()
