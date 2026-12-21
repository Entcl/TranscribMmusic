# -*- coding: utf-8 -*-
"""final_pitch.py - settle each disputed slot with an additive spectral model.

Previous estimators each failed differently: fundamental-peak picking mistook a
bass harmonic for the melody, harmonic-sum salience had octave errors, and
onset-based slotting aliased by one slot.  None of them MODELLED what is
actually in the sound.

This does.  At a disputed slot the recording contains a mixture of harmonic
sounds.  Build a dictionary of harmonic templates for every note that is
demonstrably sounding there (the bass, which the two transcriptions agree on,
plus neighbouring melody notes), then ask which candidate melody pitch explains
the energy that the known notes leave behind.  Candidates are ranked by the
energy they explain, so no arbitrary dB threshold is needed.

The decisive output is the RANK of v3b's pitch and of v5's pitch among all
chromatic candidates.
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

SONG = _os.path.join(_DATA, "song48k.f32")
SL = _os.path.join(_HERE, "slots2.json")
PR = _os.path.join(_HERE, "pair.json")
OUT = _os.path.join(_HERE, "final_pitch.json")
SR = 48000
BASE = 94.0
P, T0 = 0.24192, 0.2373
WIN = 4096
FMIN, FMAX = 80.0, 5000.0
BINS_PER_OCT = 60
SIGMA = 0.035                      # octave; ~42 cents, absorbs piano inharmonicity
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def pn(p):
    return f'{NAMES[int(p) % 12]}{int(p) // 12 - 1}'


def f_of(p):
    return 440.0 * 2 ** ((p - 69) / 12.0)


NB = int(np.ceil(np.log2(FMAX / FMIN) * BINS_PER_OCT)) + 1
BIN_HZ = FMIN * 2.0 ** (np.arange(NB) / BINS_PER_OCT)     # centre frequency
BIN_CEN = np.log2(BIN_HZ)                                  # log2 frequency


def template(p, ncols=10, weight_pow=1.2):
    """Harmonic template of one note on the log-frequency bin grid."""
    t = np.zeros(NB)
    f0 = f_of(p)
    for n in range(1, ncols + 1):
        f = f0 * n
        if f > FMAX * 1.02:
            break
        c = np.log2(f)
        t += (1.0 / n ** weight_pow) * np.exp(-0.5 * ((BIN_CEN - c) / SIGMA) ** 2)
    return t


def residualise(v, Q):
    """Component of v orthogonal to the column space of Q (columns unit-normed)."""
    if Q is None or Q.size == 0:
        return v
    return v - Q @ (Q.T @ v)


def main():
    x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    sl = json.load(open(SL))
    pr = json.load(open(PR))
    v3mel = sl['v3b_mel']
    v5mel = sl['v5_mel']
    v5bas = sl['v5_bass']

    # ---- spectrum of one window, mapped onto the log-frequency bin grid -------
    fr = np.fft.rfftfreq(WIN, 1 / SR)
    ok = (fr >= FMIN / 1.05) & (fr <= FMAX * 1.05)
    fr_ok = fr[ok]
    logf = np.log2(fr_ok)
    lo = BIN_CEN[0] - 3 * SIGMA
    hi = BIN_CEN[-1] + 3 * SIGMA
    keep = (logf >= lo) & (logf <= hi)
    fr_ok = fr_ok[keep]
    logf = logf[keep]

    def spectrum(t):
        i = int((BASE + t) * SR)
        if i < 0 or i + WIN > len(x):
            return None
        mag = np.abs(np.fft.rfft(x[i:i + WIN].astype(np.float64) * np.hanning(WIN)))
        mag = mag[ok][keep]
        y = np.zeros(NB)
        cnt = np.zeros(NB)
        b = (logf - BIN_CEN[0]) * BINS_PER_OCT
        b0 = np.floor(b).astype(int)
        w = b - b0
        for k in range(len(b)):
            j = b0[k]
            if 0 <= j < NB - 1:
                y[j] += mag[k] * (1 - w[k])
                y[j + 1] += mag[k] * w[k]
                cnt[j] += 1 - w[k]
                cnt[j + 1] += w[k]
        m = cnt > 0
        y[m] /= cnt[m]
        return y

    def sounding(notes, t, extra=0.25):
        return [z for z in notes if z['t'] - 0.03 <= t <= z['t'] + z['dur'] + extra]

    rows = []
    for r in pr['rows']:
        k, p3, p5 = r['k'], r['p3'], r['p5']
        tg = T0 + k * P
        # choose the time that maximises total tonal energy in the window
        best = (-1.0, tg + 0.010)
        for dt in np.arange(-0.020, 0.0301, 0.005):
            y = spectrum(tg + dt)
            if y is not None and y.sum() > best[0]:
                best = (float(y.sum()), tg + dt)
        t = best[1]
        y = spectrum(t)
        if y is None:
            continue
        y = y / (np.linalg.norm(y) + 1e-12)

        # ---- nuisance columns: notes we are NOT disputing -------------------
        cols = []
        used = []
        for z in sounding(v5bas, t):
            if z['k'] == k:
                continue
            cols.append(template(z['pitch']))
            used.append(pn(z['pitch']))
        for z in sounding(v5mel, t):
            if z['k'] == k:
                continue
            cols.append(template(z['pitch']))
            used.append(pn(z['pitch']))
        cols.append(np.ones(NB))              # broadband floor
        Q = np.array(cols).T
        Q = Q / (np.linalg.norm(Q, axis=0, keepdims=True) + 1e-12)
        yr = residualise(y, Q)
        yn = float(np.linalg.norm(yr)) + 1e-12

        # ---- score every chromatic candidate -------------------------------
        scores = {}
        for p in range(48, 89):
            tp = template(p)
            tpr = residualise(tp, Q)
            nt = float(np.linalg.norm(tpr)) + 1e-12
            scores[p] = float((yr @ tpr) / (yn * nt))     # cosine similarity
        order = sorted(scores, key=lambda p: -scores[p])
        rank3 = order.index(p3) + 1
        rank5 = order.index(p5) + 1
        top = order[0]

        if p3 == p5:
            verdict = 'same'
        elif rank5 < rank3:
            verdict = 'TAKE v5'
        elif rank3 < rank5:
            verdict = 'keep v3b'
        else:
            verdict = 'tie'
        rows.append({'k': k, 'p3': p3, 'p5': p5, 't': float(t),
                     's3': scores[p3], 's5': scores[p5],
                     'rank3': rank3, 'rank5': rank5,
                     'best': top, 'best_s': scores[top],
                     'nuisance': used, 'verdict': verdict,
                     'dur3': r['dur3'], 'dur5': r['dur5']})
        print(f'slot {k:4d}  v3b {pn(p3):>3} rank {rank3:2d}/{len(scores)} '
              f's={scores[p3]:.3f}   v5 {pn(p5):>3} rank {rank5:2d} '
              f's={scores[p5]:.3f}   best {pn(top):>3} s={scores[top]:.3f}   '
              f'-> {verdict}')

    take = [r for r in rows if r['verdict'] == 'TAKE v5']
    keep = [r for r in rows if r['verdict'] == 'keep v3b']
    print(f'\ntake v5 {len(take)}   keep v3b {len(keep)}   '
          f'tie {len(rows) - len(take) - len(keep)}')
    print('corrections: ' + ', '.join(f'{pn(r["p3"])}->{pn(r["p5"])}@slot{r["k"]}'
                                      for r in take))
    print('kept       : ' + ', '.join(f'{pn(r["p3"])}~{pn(r["p5"])}@slot{r["k"]}'
                                      for r in keep))
    agree = sum(1 for r in rows if r['best'] in (r['p3'], r['p5']))
    print(f'\nthe best-scoring pitch is one of the two candidates in '
          f'{agree}/{len(rows)} slots')
    json.dump(rows, open(OUT, 'w'), indent=1)
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
