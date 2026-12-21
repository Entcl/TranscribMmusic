# -*- coding: utf-8 -*-
"""final_pitch2.py - symmetric arbitration, with a self-test.

The previous run built its nuisance set from v5's melody, which contains v5's
own pitches elsewhere in the phrase; that could only ever help v3b.  This
version uses a set that is fair to both candidates: the notes on which the two
files AGREE, plus the bass (identical in both files).

It also runs an injection test: synthesise a mixture with a known melody pitch,
run the same estimator, and check that it recovers the truth.  A method that
cannot pass that test is not allowed to decide anything.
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
sys.path.insert(0, _HERE)

SONG = _os.path.join(_DATA, "song48k.f32")
SL = _os.path.join(_HERE, "slots2.json")
PR = _os.path.join(_HERE, "pair.json")
OUT = _os.path.join(_HERE, "final_pitch2.json")
SR = 48000
BASE = 94.0
P, T0 = 0.24192, 0.2373
WIN = 4096
FMIN, FMAX = 80.0, 5000.0
BINS_PER_OCT = 60
SIGMA = 0.035
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def pn(p):
    return f'{NAMES[int(p) % 12]}{int(p) // 12 - 1}'


def f_of(p):
    return 440.0 * 2 ** ((p - 69) / 12.0)


NB = int(np.ceil(np.log2(FMAX / FMIN) * BINS_PER_OCT)) + 1
BIN_CEN = np.log2(FMIN * 2.0 ** (np.arange(NB) / BINS_PER_OCT))


def template(p, ncols=10, weight_pow=1.2):
    t = np.zeros(NB)
    f0 = f_of(p)
    for n in range(1, ncols + 1):
        f = f0 * n
        if f > FMAX * 1.02:
            break
        t += (1.0 / n ** weight_pow) * np.exp(
            -0.5 * ((BIN_CEN - np.log2(f)) / SIGMA) ** 2)
    return t


def resid(v, Q):
    if Q is None or Q.size == 0:
        return v
    return v - Q @ (Q.T @ v)


FR = np.fft.rfftfreq(WIN, 1 / SR)
OK = (FR >= FMIN / 1.05) & (FR <= FMAX * 1.05)
FR_OK = FR[OK]
LOGF = np.log2(FR_OK)
KEEP = (LOGF >= BIN_CEN[0] - 3 * SIGMA) & (LOGF <= BIN_CEN[-1] + 3 * SIGMA)
FR_OK = FR_OK[KEEP]
LOGF = LOGF[KEEP]
BPOS = (LOGF - BIN_CEN[0]) * BINS_PER_OCT
BJ = np.floor(BPOS).astype(int)
BW = BPOS - BJ


def spectrum_of(x, i):
    if i < 0 or i + WIN > len(x):
        return None
    mag = np.abs(np.fft.rfft(x[i:i + WIN].astype(np.float64) * np.hanning(WIN)))[OK][KEEP]
    y = np.zeros(NB)
    cnt = np.zeros(NB)
    for k in range(len(BPOS)):
        j = BJ[k]
        if 0 <= j < NB - 1:
            y[j] += mag[k] * (1 - BW[k])
            y[j + 1] += mag[k] * BW[k]
            cnt[j] += 1 - BW[k]
            cnt[j + 1] += BW[k]
    m = cnt > 0
    y[m] /= cnt[m]
    return y / (np.linalg.norm(y) + 1e-12)


def score_all(y, nuisance_pitches):
    cols = [template(q) for q in nuisance_pitches] + [np.ones(NB)]
    Q = np.array(cols).T
    Q = Q / (np.linalg.norm(Q, axis=0, keepdims=True) + 1e-12)
    yr = resid(y, Q)
    yn = float(np.linalg.norm(yr)) + 1e-12
    out = {}
    for p in range(48, 89):
        tp = resid(template(p), Q)
        out[p] = float((yr @ tp) / (yn * (np.linalg.norm(tp) + 1e-12)))
    return out


def main():
    x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    sl = json.load(open(SL))
    pr = json.load(open(PR))
    v3mel, v5mel, v5bas = sl['v3b_mel'], sl['v5_mel'], sl['v5_bass']
    pair = {tuple(z) for z in pr['pairs']}

    # agreed notes: paired and same pitch
    agreed3, agreed5 = [], []
    for i, j in pr['pairs']:
        if v3mel[i]['pitch'] == v5mel[j]['pitch']:
            agreed3.append(v3mel[i])
            agreed5.append(v5mel[j])

    def sounding(notes, t, skip_k, extra=0.25):
        return [z['pitch'] for z in notes
                if z['k'] != skip_k and z['t'] - 0.03 <= t <= z['t'] + z['dur'] + extra]

    def judge(y, t, k, p3, p5):
        # nuisance = notes both files agree are there, plus the bass
        nuis = sounding(agreed5, t, k) + sounding(v5bas, t, k)
        sc = score_all(y, nuis)
        order = sorted(sc, key=lambda p: -sc[p])
        return sc, order.index(p3) + 1, order.index(p5) + 1, order[0]

    # ---------------- injection test -------------------------------------
    print('INJECTION TEST (does the estimator recover a known pitch?)')
    try:
        import render_wav as RW
    except Exception as e:
        RW = None
        print(f'  cannot import render_wav ({e}); skipping control')

    ctrl_ok = ctrl_tot = 0
    if RW is not None:
        rng = np.random.default_rng(7)
        for trial in range(12):
            k = int(rng.choice([18, 20, 33, 35, 41, 43, 47, 57, 59, 64, 66, 71]))
            tg = T0 + k * P
            truth = int(rng.choice([55, 57, 59, 60, 62, 64, 65, 67, 69, 71, 72,
                                    74, 76, 77, 79, 81]))
            while abs(truth - v3mel[[z['k'] for z in v3mel].index(k)]['pitch']) < 2 \
                    and abs(truth - v5mel[[z['k'] for z in v5mel].index(k)]['pitch']) < 2:
                truth = int(rng.choice([55, 57, 59, 60, 62, 64, 65, 67, 69, 71, 72,
                                        74, 76, 77, 79, 81]))
            ev = []
            for z in sounding(agreed5, tg + 0.05, k):
                ev.append((tg, tg + 0.30, z, 90))
            for z in v5bas:
                if z['k'] != k and z['t'] - 0.03 <= tg + 0.05 <= z['t'] + z['dur'] + 0.25:
                    ev.append((z['t'], z['t'] + z['dur'], z['pitch'], 90))
            ev.append((tg, tg + 0.30, truth, 90))
            total = max(e[1] for e in ev) + 0.4
            sig = RW.render(ev, total, sr=SR, tail=0.2)
            if sig.ndim > 1:
                sig = sig.mean(axis=1)
            # the render starts at t = 0, so index by the absolute time
            y = spectrum_of(sig.astype(np.float32), int((tg + 0.05) * SR))
            if y is None:
                continue
            nuis = sounding(agreed5, tg + 0.05, k) + \
                [z['pitch'] for z in v5bas
                 if z['k'] != k and z['t'] - 0.03 <= tg + 0.05 <= z['t'] + z['dur'] + 0.25]
            sc = score_all(y, nuis)
            best = max(sc, key=lambda p: sc[p])
            ok = abs(best - truth) <= 1
            ctrl_tot += 1
            ctrl_ok += ok
            print(f'  trial {trial:2d} slot {k:3d}: true {pn(truth):>3} -> '
                  f'estimated {pn(best):>3}  {"OK" if ok else "MISS"}')
    if ctrl_tot:
        print(f'  control accuracy {ctrl_ok}/{ctrl_tot}')
        if ctrl_ok < ctrl_tot * 0.7:
            print('  !! the estimator is not reliable enough to decide; '
                  'reporting results but not acting on them')

    # ---------------- real arbitration ----------------------------------
    print('\nARBITRATION (symmetric nuisance set)')
    rows = []
    for r in pr['rows']:
        k, p3, p5 = r['k'], r['p3'], r['p5']
        if p3 == p5:
            continue
        tg = T0 + k * P
        best = (-1.0, tg + 0.012)
        for dt in np.arange(-0.020, 0.0301, 0.005):
            i = int((BASE + tg + dt) * SR)
            y = spectrum_of(x, i)
            if y is not None and y.sum() > best[0]:
                best = (float(y.sum()), tg + dt)
        t = best[1]
        y = spectrum_of(x, int((BASE + t) * SR))
        if y is None:
            continue
        sc, r3, r5, top = judge(y, t, k, p3, p5)
        if r5 < r3:
            verdict = 'TAKE v5'
        elif r3 < r5:
            verdict = 'keep v3b'
        else:
            verdict = 'tie'
        rows.append({'k': k, 'p3': p3, 'p5': p5, 't': float(t),
                     's3': sc[p3], 's5': sc[p5], 'rank3': r3, 'rank5': r5,
                     'best': top, 'verdict': verdict,
                     'dur3': r['dur3'], 'dur5': r['dur5']})
        print(f'  slot {k:4d}  v3b {pn(p3):>3} rank {r3:2d} s={sc[p3]:+.3f}   '
              f'v5 {pn(p5):>3} rank {r5:2d} s={sc[p5]:+.3f}   '
              f'best {pn(top):>3}   -> {verdict}')

    take = [r for r in rows if r['verdict'] == 'TAKE v5']
    keep = [r for r in rows if r['verdict'] == 'keep v3b']
    print(f'\ntake v5 {len(take)}   keep v3b {len(keep)}')
    print('corrections: ' + ', '.join(f'{pn(r["p3"])}->{pn(r["p5"])}@slot{r["k"]}'
                                      for r in take))
    json.dump({'rows': rows, 'ctrl_ok': ctrl_ok, 'ctrl_tot': ctrl_tot},
              open(OUT, 'w'), indent=1)
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
