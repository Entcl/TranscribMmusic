# -*- coding: utf-8 -*-
"""target_check.py - 2x2 discrimination test on the two applied pitch changes.

For each slot, synthesise a mixture twice: once with v3b's pitch, once with v5's,
using the SAME surrounding context (the notes both files agree on, plus the
bass).  Then run the estimator blind and see which it recovers.  A change is only
justified if the estimator gets BOTH directions right -- otherwise it cannot tell
the two candidates apart and the "win" was noise.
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

import render_wav as RW
from final_pitch2 import (BASE, P, T0, SR, spectrum_of, score_all, pn)

SL = _os.path.join(_HERE, "slots2.json")
FP = _os.path.join(_HERE, "final_pitch2.json")
PR = _os.path.join(_HERE, "pair.json")
SLOTS = [42, 55]


def main():
    sl = json.load(open(SL))
    fp = {r['k']: r for r in json.load(open(FP))['rows']}
    pr = json.load(open(PR))
    v3mel, v5mel, v5bas = sl['v3b_mel'], sl['v5_mel'], sl['v5_bass']

    agreed = []
    for i, j in pr['pairs']:
        if v3mel[i]['pitch'] == v5mel[j]['pitch']:
            agreed.append(v3mel[i])

    for k in SLOTS:
        r = fp[k]
        p3, p5 = r['p3'], r['p5']
        tg = T0 + k * P
        print(f'\n=== slot {k}: {pn(p3)} vs {pn(p5)}  '
              f'(model ranks {r["rank3"]} vs {r["rank5"]})')

        # context: agreed notes and bass sounding around this slot
        ctx = []
        for z in agreed:
            if z['k'] != k and z['t'] - 0.03 <= tg + 0.10 <= z['t'] + z['dur'] + 0.25:
                ctx.append((z['t'], z['t'] + z['dur'], z['pitch'], 90))
        for z in v5bas:
            if z['k'] != k and z['t'] - 0.03 <= tg + 0.10 <= z['t'] + z['dur'] + 0.25:
                ctx.append((z['t'], z['t'] + z['dur'], z['pitch'], 90))
        nuis = [c[2] for c in ctx]
        print(f'  context ({len(nuis)} notes): '
              f'{[pn(q) for q in nuis]}')

        for truth in (p3, p5):
            ev = ctx + [(tg, tg + 0.30, truth, 90)]
            total = max(e[1] for e in ev) + 0.5
            sig = RW.render(ev, total, sr=SR, tail=0.2)
            if sig.ndim > 1:
                sig = sig.mean(axis=1)
            sig = np.asarray(sig, dtype=np.float32)
            # the render starts at t=0, so index by the absolute time
            y = spectrum_of(sig, int((tg + 0.10) * SR))
            if y is None:
                print(f'  truth {pn(truth)}: window unavailable')
                continue
            sc = score_all(y, nuis)
            order = sorted(sc, key=lambda p: -sc[p])
            got = order[0]
            r3, r5 = order.index(p3) + 1, order.index(p5) + 1
            ok = abs(got - truth) <= 1
            print(f'  truth {pn(truth):>3} -> best {pn(got):>3} '
                  f'(rank of {pn(p3)} = {r3}, rank of {pn(p5)} = {r5})  '
                  f'{"OK" if ok else "MISS"}')


if __name__ == '__main__':
    main()
