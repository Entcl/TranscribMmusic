# -*- coding: utf-8 -*-
"""match.py - decide each disputed slot by matching the RENDERS to the recording.

Every earlier attempt tried to name the pitch of the recording from its
spectrum, and each estimator failed in a different way (harmonics of the bass,
octave errors, slot aliasing).  This test asks a different and much more direct
question: in this slot, which of the two already-rendered candidates is closer
to the real audio?

Because both files carry the same bass and the same neighbouring notes, those
parts are identical in the two renders and cancel.  What is left is essentially
the disputed melody note, so the comparison isolates exactly the thing in doubt.
Spectra are normalised, so the synth-vs-piano timbre difference affects both
candidates alike.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import json
import sys
import wave

import numpy as np

sys.path.insert(0, _PROJ)
import mido

ONE = _DATA
MIX = ONE + r'\abc_orig_v3b_v5.wav'
R3 = ONE + r'\1m34-2m03transcription_rhythm_v3b.wav'
R5 = ONE + r'\1m34-2m03transcription_rhythm_v5.wav'
SL = _os.path.join(_HERE, "slots2.json")
PR = _os.path.join(_HERE, "pair.json")
OUT = _os.path.join(_HERE, "match.json")
SR = 44100
P, T0 = 0.24192, 0.2373
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def pn(p):
    return f'{NAMES[int(p) % 12]}{int(p) // 12 - 1}'


def rd(p):
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


WIN = 8192          # 186 ms at 44.1 kHz
FR = np.fft.rfftfreq(WIN, 1 / SR)
BAND = (FR >= 140) & (FR <= 2600)


def spec(x, t):
    i = int(t * SR)
    if i < 0 or i + WIN > len(x):
        return None
    s = np.abs(np.fft.rfft(x[i:i + WIN] * np.hanning(WIN)))[BAND]
    s = s / (np.linalg.norm(s) + 1e-12)
    return s


def dist(a, b):
    return float(np.linalg.norm(a - b))


def main():
    mix, srm = rd(MIX)
    assert srm == SR
    s1 = mix[:int(26.2 * SR)]
    r3, _ = rd(R3)
    r5, _ = rd(R5)
    print(f'S1 {len(s1) / SR:.2f}s  v3b render {len(r3) / SR:.2f}s  '
          f'v5 render {len(r5) / SR:.2f}s')

    d = json.load(open(SL))
    pr = json.load(open(PR))
    rows = pr['rows']

    # candidate time for a slot: the recording's own phase is ~+9 ms, but use a
    # short search so a small misalignment cannot decide the answer
    def best_pair(k, off):
        best = (1e9, None, None, 0.0)
        for dt in np.arange(-0.030, 0.0301, 0.005):
            t = T0 + k * P + off + dt
            a = spec(s1, t)
            if a is None:
                continue
            b3 = spec(r3, t)
            b5 = spec(r5, t)
            if b3 is None or b5 is None:
                continue
            v = min(dist(a, b3), dist(a, b5))
            if v < best[0]:
                best = (v, dist(a, b3), dist(a, b5), t)
        return best

    # control: slots where the two files agree on the pitch
    ctrl = []
    for r in rows:
        if r['p3'] == r['p5']:
            v, d3, d5, t = best_pair(r['k'], 0.009)
            if d3 is not None:
                ctrl.append(d5 - d3)
    ctrl = np.array(ctrl)
    print(f'\nCONTROL: {len(ctrl)} slots where both files agree on the pitch')
    print(f'  distance difference (v5 - v3b): median {np.median(ctrl):+.4f}  '
          f'sd {ctrl.std():.4f}  |diff| median {np.median(np.abs(ctrl)):.4f}')
    print('  (should be near zero; it measures how much the method drifts on its own)')

    noise = float(np.median(np.abs(ctrl))) if len(ctrl) else 0.01
    print(f'  so a difference must exceed about {2 * noise:.4f} to mean anything')

    out = []
    print(f"\n{'slot':>5} {'v3b':>4} {'v5':>4} | {'d(v3b)':>7} {'d(v5)':>7} "
          f"{'delta':>8} | verdict")
    print('-' * 66)
    for r in rows:
        if r['p3'] == r['p5']:
            continue
        v, d3, d5, t = best_pair(r['k'], 0.009)
        if d3 is None:
            continue
        delta = d5 - d3            # <0 means the v5 candidate is closer
        if delta < -2 * noise:
            verdict = 'TAKE v5'
        elif delta > 2 * noise:
            verdict = 'keep v3b'
        else:
            verdict = 'unclear'
        out.append({'k': r['k'], 'p3': r['p3'], 'p5': r['p5'], 'd3': d3, 'd5': d5,
                    'delta': delta, 'verdict': verdict, 't': t,
                    'dur3': r['dur3'], 'dur5': r['dur5']})
        print(f'{r["k"]:5d} {pn(r["p3"]):>4} {pn(r["p5"]):>4} | {d3:7.4f} {d5:7.4f} '
              f'{delta:+8.4f} | {verdict}')

    take = [x for x in out if x['verdict'] == 'TAKE v5']
    keep = [x for x in out if x['verdict'] == 'keep v3b']
    unc = [x for x in out if x['verdict'] == 'unclear']
    print(f'\ntake v5 {len(take)}   keep v3b {len(keep)}   unclear {len(unc)}')
    print('corrections: ' + ', '.join(f'{pn(x["p3"])}->{pn(x["p5"])}@slot{x["k"]}'
                                      for x in take))
    if unc:
        print('unclear    : ' + ', '.join(f'{pn(x["p3"])}~{pn(x["p5"])}@slot{x["k"]}'
                                          for x in unc))
    json.dump({'rows': out, 'noise': noise,
               'ctrl_median': float(np.median(ctrl)),
               'ctrl_sd': float(ctrl.std())}, open(OUT, 'w'), indent=1)
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
