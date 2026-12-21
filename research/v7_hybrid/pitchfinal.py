# -*- coding: utf-8 -*-
"""pitchfinal.py - per-slot pitch test, each candidate evaluated at its own onset.

For every slot where v3b and v5 carry a different pitch, measure how much
harmonic energy the recording actually has at each candidate fundamental,
sampling at that line's own onset time (v3b is not on the grid, so a single
shared sample point would bias the test).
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
SONG = _os.path.join(_DATA, "song48k.f32")
V3B = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
V5 = ONE + r'\1m34-2m03transcription_rhythm_v5.mid'
SR = 48000
BASE = 94.0
P, T0 = 0.24192, 0.2373
MEL_TOP_MIN = 67
WIN = 4096
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def pn(p):
    return f'{NAMES[p % 12]}{p // 12 - 1}'


def f_of(p):
    return 440.0 * 2 ** ((p - 69) / 12.0)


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
    _, bass = split(V3B)
    bset = {(round(o, 4), round(f, 4), p) for o, f, p in bass}
    return sorted([n for n in notes_of(V5)
                   if (round(n[0], 4), round(n[1], 4), n[2]) not in bset])


def spectrum(x, t, off=0.055):
    i = int((BASE + t + off) * SR)
    if i < 0 or i + WIN > len(x):
        return None
    seg = x[i:i + WIN].astype(np.float64) * np.hanning(WIN)
    sp = np.abs(np.fft.rfft(seg, WIN * 4))
    fr = np.fft.rfftfreq(WIN * 4, 1 / SR)
    return sp, fr


def harm(sp, fr, p, tol=30):
    """fundamental + weighted harmonics, plus the fraction of band energy explained."""
    s = 0.0
    for k, w in ((1, 1.0), (2, 0.55), (3, 0.3), (4, 0.18)):
        f = f_of(p) * k
        if f > 4000:
            break
        sel = np.abs(1200 * np.log2(np.maximum(fr, 1e-9) / f)) < tol
        if sel.any():
            s += w * float(sp[sel].max())
    return s


def main():
    x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    m3, _ = split(V3B)
    m5 = v5_melody()

    # pair by slot index
    def by_slot(mel):
        d = {}
        for o, f, p in mel:
            k = int(round((o - T0) / P))
            if k not in d:
                d[k] = (o, f, p)
        return d

    s3, s5 = by_slot(m3), by_slot(m5)
    rows = []
    for k in sorted(set(s3) & set(s5)):
        if s3[k][2] == s5[k][2]:
            continue
        o3, f3, p3 = s3[k]
        o5, f5, p5 = s5[k]
        A = spectrum(x, o3)
        B = spectrum(x, o5)
        if A is None or B is None:
            continue
        # score each candidate at its own onset
        a_at_a = harm(*A, p3)
        b_at_a = harm(*A, p5)
        a_at_b = harm(*B, p3)
        b_at_b = harm(*B, p5)
        # normalise per sample point, then average the two evidence sources
        r1 = a_at_a / (a_at_a + b_at_a + 1e-12)
        r2 = a_at_b / (a_at_b + b_at_b + 1e-12)
        vote3 = 0.5 * r1 + 0.5 * r2
        margin = 20 * np.log10((vote3 + 1e-6) / (1 - vote3 + 1e-6))
        rows.append((k, p3, p5, vote3, margin, o3, o5))

    win3 = sum(1 for r in rows if r[3] > 0.58)
    win5 = sum(1 for r in rows if r[3] < 0.42)
    tie = len(rows) - win3 - win5
    print(f'{len(rows)} slots where the two lines disagree')
    print(f'  recording supports v3b: {win3}   v5: {win5}   unclear: {tie}')
    print(f'\n{"slot":>5} {"v3b":>4} {"v5":>4} {"v3b share":>10} {"margin dB":>10}')
    print('-' * 44)
    for k, p3, p5, v, m, o3, o5 in rows:
        flag = '  << v3b' if v > 0.58 else ('  << v5' if v < 0.42 else '')
        print(f'{k:5d} {pn(p3):>4} {pn(p5):>4} {v:10.2f} {m:+10.1f}{flag}')

    strong = [r for r in rows if abs(r[4]) > 6]
    print(f'\nonly the clear cases (|margin| > 6 dB): v3b '
          f'{sum(1 for r in strong if r[3] > 0.5)}, '
          f'v5 {sum(1 for r in strong if r[3] < 0.5)}')


if __name__ == '__main__':
    main()
