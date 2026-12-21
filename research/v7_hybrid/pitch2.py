# -*- coding: utf-8 -*-
"""pitch2.py - align each note to the recording by its own pitch, then judge.

Two problems killed the earlier estimators:
  * a single global shift cannot be trusted (a whole slot is nearly as good as
    the true one, because the recording has an attack in almost every slot);
  * judging a pitch by its fundamental alone mistakes a bass harmonic for a
    melody note.

So: for each note, search a small window around its notated onset for the moment
that maximises a HARMONIC-SUM salience of the labelled pitch.  That gives the
note's real position and a level-invariant score.  Then compare the two files'
candidates at the same measured position.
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
OUT = _os.path.join(_HERE, "pitch2.json")
SR = 48000
BASE = 94.0
P, T0 = 0.24192, 0.2373
MEL_TOP_MIN = 67
WIN = 2048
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


class Analyzer:
    def __init__(self, x):
        self.x = x
        self.w = np.hanning(WIN)
        self.fr = np.fft.rfftfreq(WIN * 2, 1 / SR)
        self.band = (self.fr >= 55) & (self.fr <= 4000)

    def spec(self, t):
        i = int((BASE + t) * SR)
        if i < 0 or i + WIN > len(self.x):
            return None
        seg = self.x[i:i + WIN].astype(np.float64) * self.w
        return np.abs(np.fft.rfft(seg, WIN * 2))

    def salience(self, sp, p, nharm=5, cents=30):
        """Harmonic sum, 1/n weighted, normalised by total band energy."""
        if sp is None:
            return 0.0
        tot = float(sp[self.band].sum()) + 1e-12
        f0 = f_of(p)
        acc = 0.0
        for n in range(1, nharm + 1):
            f = f0 * n
            if f > SR / 2 - 200:
                break
            lo = f * 2 ** (-cents / 1200)
            hi = f * 2 ** (cents / 1200)
            sel = (self.fr >= lo) & (self.fr <= hi)
            if sel.any():
                acc += (1.0 / n) * float(sp[sel].max())
        return acc / tot

    def best_time(self, t0, p, span=0.090, step=0.004):
        best = (-1.0, t0)
        for d in np.arange(-span, span + 1e-9, step):
            s = self.salience(self.spec(t0 + d), p)
            if s > best[0]:
                best = (s, t0 + d)
        return best


def main():
    x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    A = Analyzer(x)
    m3, b3 = split(V3B)
    m5, b5 = split(V5)

    print('self-alignment of each file against the recording')
    res = {}
    for tag, mel in (('v3b', m3), ('v5', m5)):
        deltas, sals = [], []
        for on, off, p, v in mel:
            s, t = A.best_time(on, p)
            deltas.append((t - on) * 1000)
            sals.append(s)
        d = np.array(deltas)
        print(f'  {tag}: best-offset median {np.median(d):+7.1f} ms  '
              f'sd {d.std():5.1f}  |d|<=12 ms {100 * (np.abs(d) <= 12).mean():3.0f}%'
              f'   salience median {np.median(sals):.4f}')
        res[tag] = {'delta_median': float(np.median(d)),
                    'delta_sd': float(d.std()), 'sal': float(np.median(sals))}

    # match the two melodies by onset order, then judge pitch at a shared time
    print('\nnote-by-note pitch judgement (matched by onset order)')
    a3 = [(on, off, p) for on, off, p, v in m3]
    a5 = [(on, off, p) for on, off, p, v in m5]
    # dynamic-programming alignment on onset time after removing each file's bias
    d3 = np.median([A.best_time(o, p)[1] - o for o, f, p in a3])
    d5 = np.median([A.best_time(o, p)[1] - o for o, f, p in a5])
    n, m = len(a3), len(a5)
    INF = 1e9
    cost = np.full((n + 1, m + 1), INF)
    back = np.zeros((n + 1, m + 1), dtype=np.int8)
    cost[0, 0] = 0.0
    gap = 0.055                      # 55 ms penalty for an unmatched note
    for i in range(n + 1):
        for j in range(m + 1):
            if cost[i, j] >= INF and not (i == 0 and j == 0):
                if i == 0 and j == 0:
                    continue
            c = cost[i, j]
            if c >= INF:
                continue
            if i < n and j < m:
                dt = abs((a3[i][0] + d3) - (a5[j][0] + d5))
                v = c + dt
                if v < cost[i + 1, j + 1]:
                    cost[i + 1, j + 1] = v
                    back[i + 1, j + 1] = 0
            if i < n:
                v = c + gap
                if v < cost[i + 1, j]:
                    cost[i + 1, j] = v
                    back[i + 1, j] = 1
            if j < m:
                v = c + gap
                if v < cost[i, j + 1]:
                    cost[i, j + 1] = v
                    back[i, j + 1] = 2
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        b = back[i, j]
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
    matched = [(p, q) for p, q in pairs if p is not None and q is not None]
    print(f'  aligned {len(matched)} pairs; '
          f'{sum(1 for p, q in pairs if q is None)} v3b-only, '
          f'{sum(1 for p, q in pairs if p is None)} v5-only')

    rows = []
    print(f"\n{'#':>3} {'v3b':>4} {'v5':>4} {'t_rec':>7} | {'S(v3b)':>7} {'S(v5)':>7} "
          f"{'margin':>7} | verdict")
    for p, q in matched:
        on3, off3, pit3 = a3[p]
        on5, off5, pit5 = a5[q]
        # judge at the recording position each candidate claims, and take the
        # one that its own search supports; report both at the v3b position
        s3, t3 = A.best_time(on3, pit3)
        s5, t5 = A.best_time(on5, pit5)
        tref = (t3 + t5) / 2
        v3 = A.salience(A.spec(tref), pit3)
        v5_ = A.salience(A.spec(tref), pit5)
        ref = max(v3, v5_, 1e-12)
        m3db = 20 * np.log10(v3 / ref + 1e-9)
        m5db = 20 * np.log10(v5_ / ref + 1e-9)
        margin = m3db - m5db
        if pit3 == pit5:
            verdict = 'same'
        elif margin >= 4:
            verdict = 'keep v3b'
        elif margin <= -4:
            verdict = 'TAKE v5'
        else:
            verdict = 'unclear'
        rows.append({'i3': p, 'i5': q, 'p3': pit3, 'p5': pit5,
                     't3': on3, 't5': on5, 'tref': float(tref),
                     'margin_db': float(margin), 'verdict': verdict})
        if pit3 != pit5:
            print(f'{p:3d} {pn(pit3):>4} {pn(pit5):>4} {tref:7.3f} | '
                  f'{m3db:7.1f} {m5db:7.1f} {margin:+7.1f} | {verdict}')

    diff = [r for r in rows if r['p3'] != r['p5']]
    take = [r for r in diff if r['verdict'] == 'TAKE v5']
    keep = [r for r in diff if r['verdict'] == 'keep v3b']
    unc = [r for r in diff if r['verdict'] == 'unclear']
    print(f'\ndisputed {len(diff)}: take v5 {len(take)}, keep v3b {len(keep)}, '
          f'unclear {len(unc)}')
    print('corrections: ' + ', '.join(f'{pn(r["p3"])}->{pn(r["p5"])}' for r in take))
    print('kept     : ' + ', '.join(f'{pn(r["p3"])}~{pn(r["p5"])}' for r in keep))
    if unc:
        print('unclear  : ' + ', '.join(f'{pn(r["p3"])}~{pn(r["p5"])}' for r in unc))
    json.dump({'rows': rows, 'd3': float(d3), 'd5': float(d5),
               'self': res}, open(OUT, 'w'), indent=1)
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
