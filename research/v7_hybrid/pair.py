# -*- coding: utf-8 -*-
"""pair.py - robust note-to-note correspondence, then pitch arbitration.

Two earlier mistakes:
  * pairing by raw onset time failed because the files are ~22 ms apart;
  * pairing by rounded slot alone produced spurious "differences" wherever one
    file has an extra or missing note, because the sequences then slide.

Fix: align the two melodies by SLOT INDEX with dynamic programming.  Slots are
reliable (both files sit on the grid to within 0.1 slot), and DP absorbs
insertions and deletions properly.  Only then compare pitches, and judge each
disagreement in the recording with a harmonic-sum salience that ignores level
and rejects candidates explainable as harmonics of a sounding bass note.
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
SONG = _os.path.join(_DATA, "song48k.f32")
V3B = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
V5 = ONE + r'\1m34-2m03transcription_rhythm_v5.mid'
SL = _os.path.join(_HERE, "slots2.json")
OUT = _os.path.join(_HERE, "pair.json")
SR = 48000
BASE = 94.0
P, T0 = 0.24192, 0.2373
MEL_TOP_MIN = 67
WIN = 4096
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def pn(p):
    return f'{NAMES[int(p) % 12]}{int(p) // 12 - 1}'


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


class Spec:
    def __init__(self, x):
        self.x = x
        self.w = np.hanning(WIN)
        self.fr = np.fft.rfftfreq(WIN * 2, 1 / SR)
        self.band = (self.fr >= 55) & (self.fr <= 5000)

    def at(self, t):
        i = int((BASE + t) * SR)
        if i < 0 or i + WIN > len(self.x):
            return None
        return np.abs(np.fft.rfft(self.x[i:i + WIN].astype(np.float64) * self.w,
                                  WIN * 2))

    def sal(self, sp, p, nharm=5, cents=35):
        if sp is None:
            return 0.0
        tot = float(sp[self.band].sum()) + 1e-12
        f0 = f_of(p)
        acc = 0.0
        for n in range(1, nharm + 1):
            f = f0 * n
            if f > SR / 2 - 300:
                break
            sel = ((self.fr >= f * 2 ** (-cents / 1200))
                   & (self.fr <= f * 2 ** (cents / 1200)))
            if sel.any():
                acc += (1.0 / n) * float(sp[sel].max())
        return acc / tot

    def best(self, t, p, span=0.040, step=0.004):
        best = (-1.0, t)
        for d in np.arange(-span, span + 1e-9, step):
            v = self.sal(self.at(t + d), p)
            if v > best[0]:
                best = (v, t + d)
        return best


def main():
    x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    S = Spec(x)
    d = json.load(open(SL))
    n3 = d['v3b_mel']
    n5 = d['v5_mel']
    b3 = d['v3b_bass']
    n, m = len(n3), len(n5)

    # DP over slot index; match cost = slot distance, gap cost = 0.70 slot
    GAP = 0.70
    INF = 1e9
    C = np.full((n + 1, m + 1), INF)
    B = np.zeros((n + 1, m + 1), dtype=np.int8)
    C[0, 0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            c = C[i, j]
            if c >= INF:
                continue
            if i < n and j < m:
                v = c + abs(n3[i]['k'] - n5[j]['k'])
                if v < C[i + 1, j + 1]:
                    C[i + 1, j + 1] = v
                    B[i + 1, j + 1] = 0
            if i < n and c + GAP < C[i + 1, j]:
                C[i + 1, j] = c + GAP
                B[i + 1, j] = 1
            if j < m and c + GAP < C[i, j + 1]:
                C[i, j + 1] = c + GAP
                B[i, j + 1] = 2

    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        b = B[i, j]
        if i > 0 and j > 0 and b == 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and b == 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()

    mat = [(p, q) for p, q in pairs if p is not None and q is not None]
    o3 = [p for p, q in pairs if q is None]
    o5 = [q for p, q in pairs if p is None]
    print(f'melody notes: v3b {n}, v5 {m}')
    print(f'paired {len(mat)}   v3b-only {len(o3)}   v5-only {len(o5)}')
    for p in o3:
        z = n3[p]
        print(f'  v3b only: slot {z["k"]:4d} {pn(z["pitch"]):3s} '
              f'{z["dur"] * 1000:5.0f}ms')
    for q in o5:
        z = n5[q]
        print(f'  v5  only: slot {z["k"]:4d} {pn(z["pitch"]):3s} '
              f'{z["dur"] * 1000:5.0f}ms')

    diff = [(p, q) for p, q in mat if n3[p]['pitch'] != n5[q]['pitch']]
    print(f'\npaired notes with the same pitch: {len(mat) - len(diff)}')
    print(f'paired notes with a different pitch: {len(diff)}\n')

    # bass, for harmonic rejection
    bass_iv = [(b['t'], b['t'] + b['dur'], b['pitch']) for b in b3]

    def bass_expl(p, t):
        for t0, t1, bp in bass_iv:
            if t0 - 0.03 <= t <= t1 + 0.03:
                for h in range(2, 7):
                    if abs(1200 * np.log2(f_of(p) / (f_of(bp) * h))) < 35:
                        return f'h{h} of {pn(bp)}'
        return None

    rows = []
    print(f"{'slot':>5} {'v3b':>4} {'v5':>4} | {'S3':>7} {'S5':>7} {'margin':>7} "
          f"| {'note':<16} | verdict")
    print('-' * 92)
    for p, q in diff:
        a, b = n3[p], n5[q]
        k = int(round((a['k'] + b['k']) / 2))
        tg = T0 + k * P
        # search the best time for the pair jointly
        best = (-1, tg)
        for dd in np.arange(-0.045, 0.0451, 0.003):
            sp = S.at(tg + dd)
            v = max(S.sal(sp, a['pitch']), S.sal(sp, b['pitch']))
            if v > best[0]:
                best = (v, tg + dd)
        t = best[1]
        sp = S.at(t)
        sa = S.sal(sp, a['pitch'])
        sb = S.sal(sp, b['pitch'])
        ref = max(sa, sb, 1e-12)
        da = 20 * np.log10(sa / ref + 1e-9)
        db = 20 * np.log10(sb / ref + 1e-9)
        margin = da - db

        ea = bass_expl(a['pitch'], t)
        eb = bass_expl(b['pitch'], t)
        note = ''
        if ea and not eb:
            note = f'v3b={ea}'
        elif eb and not ea:
            note = f'v5={eb}'
        elif ea and eb:
            note = 'both harmonic'

        if a['pitch'] == b['pitch']:
            v = 'same'
        elif ea and not eb:
            v = 'TAKE v5'
        elif eb and not ea:
            v = 'keep v3b'
        elif margin >= 5:
            v = 'keep v3b'
        elif margin <= -5:
            v = 'TAKE v5'
        else:
            v = 'unclear'
        rows.append({'k': k, 'i3': p, 'i5': q, 'p3': a['pitch'], 'p5': b['pitch'],
                     'dur3': a['dur'], 'dur5': b['dur'], 't': float(t),
                     's3_db': float(da), 's5_db': float(db),
                     'margin_db': float(margin), 'note': note, 'verdict': v})
        print(f'{k:5d} {pn(a["pitch"]):>4} {pn(b["pitch"]):>4} | {da:7.1f} '
              f'{db:7.1f} {margin:+7.1f} | {note:<16} | {v}')

    take = [r for r in rows if r['verdict'] == 'TAKE v5']
    keep = [r for r in rows if r['verdict'] == 'keep v3b']
    unc = [r for r in rows if r['verdict'] == 'unclear']
    print(f'\ntake v5 {len(take)}   keep v3b {len(keep)}   unclear {len(unc)}')
    print('corrections: ' + ', '.join(f'{pn(r["p3"])}->{pn(r["p5"])}@slot{r["k"]}'
                                      for r in take))
    if unc:
        print('unclear    : ' + ', '.join(f'{pn(r["p3"])}~{pn(r["p5"])}@slot{r["k"]}'
                                          for r in unc))

    json.dump({'rows': rows, 'pairs': [[p, q] for p, q in mat],
               'only3': o3, 'only5': o5}, open(OUT, 'w'), indent=1)
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
