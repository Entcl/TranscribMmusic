# -*- coding: utf-8 -*-
"""arbiter.py - final, conservative verdict on each disputed slot.

For each slot where v3b and v5 disagree, measure in the recording:
  * the fundamental energy at each candidate, +-25 cents
  * whether that energy can be explained as a harmonic of a bass note that is
    sounding at the same moment (the trap that broke the earlier estimator)

A correction is only accepted when the loser is clearly absent, the winner is
clearly present, and the winner is not merely a bass harmonic.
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
OUT = _os.path.join(_HERE, "arbiter.json")
SR = 48000
BASE = 94.0
P, T0 = 0.24192, 0.2373
MEL_TOP_MIN = 67
WIN = 8192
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


def spectrum(x, t, off=0.045):
    i = int((BASE + t + off) * SR)
    if i < 0 or i + WIN > len(x):
        return None
    seg = x[i:i + WIN].astype(np.float64) * np.hanning(WIN)
    sp = np.abs(np.fft.rfft(seg, WIN * 4))
    fr = np.fft.rfftfreq(WIN * 4, 1 / SR)
    return sp, fr


def fund(sp, fr, p, cents=25):
    f = f_of(p)
    sel = np.abs(1200 * np.log2(np.maximum(fr, 1e-9) / f)) < cents
    return float(sp[sel].max()) if sel.any() else 0.0


def main():
    x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    m3, b3 = split(V3B)
    m5, b5 = split(V5)

    def by_slot(mel):
        d = {}
        for o, f, p in mel:
            d.setdefault(int(round((o - T0) / P)), (o, f, p))
        return d

    s3, s5 = by_slot(m3), by_slot(m5)
    both = sorted(set(s3) & set(s5))
    disp = [k for k in both if s3[k][2] != s5[k][2]]
    print(f'{len(disp)} slots carry different pitches\n')

    rows = []
    print(f"{'slot':>5} {'v3b':>4} {'v5':>4} | {'fund v3b':>9} {'fund v5':>8} "
          f"{'margin':>7} | {'bass-expl?':>18} | verdict")
    print('-' * 96)
    for k in disp:
        o3, f3, p3 = s3[k]
        o5, f5, p5 = s5[k]
        t = T0 + k * P + 0.0088          # the recording's own median phase
        spec = spectrum(x, t)
        if spec is None:
            continue
        sp, fr = spec
        a, b = fund(sp, fr, p3), fund(sp, fr, p5)
        ref = max(a, b, 1e-12)
        da = 20 * np.log10(a / ref + 1e-9)
        db = 20 * np.log10(b / ref + 1e-9)
        margin = da - db                  # >0 means v3b's pitch wins

        # is either candidate explainable as a harmonic of a sounding bass note?
        sounding = [bp for bo, bf, bp in b3 if bo - 0.02 <= t <= bf + 0.02]
        expl = []
        for name, p in (('v3b', p3), ('v5', p5)):
            for bp in sounding:
                fb = f_of(bp)
                for n in range(2, 6):
                    if abs(1200 * np.log2(f_of(p) / (fb * n))) < 30:
                        expl.append(f'{name}=h{n}({pn(bp)})')
        expl_s = ','.join(expl) if expl else '-'

        # accept only a clean, non-harmonic, decisive win
        if margin >= 6 and 'v3b=h' not in expl_s.replace('v5=h', ''):
            v = 'keep v3b'
            accept = False
        elif margin <= -6 and not any(e.startswith('v5=h') for e in expl):
            v = 'TAKE v5'
            accept = True
        else:
            v = 'unclear'
            accept = False
        rows.append({'slot': k, 'p3': p3, 'p5': p5, 'margin_db': margin,
                     'explained': expl, 'accept': accept, 't3': o3, 't5': o5,
                     'dur3': f3 - o3, 'dur5': f5 - o5})
        print(f'{k:5d} {pn(p3):>4} {pn(p5):>4} | {da:9.1f} {db:8.1f} '
              f'{margin:+7.1f} | {expl_s:>18} | {v}')

    take = [r for r in rows if r['accept']]
    keep = [r for r in rows if not r['accept'] and r['margin_db'] >= 6]
    unclear = [r for r in rows if not r['accept'] and abs(r['margin_db']) < 6]
    print(f'\ntake v5: {len(take)}   keep v3b (decisive): {len(keep)}   '
          f'unclear: {len(unclear)}')
    print('corrections: ' + ', '.join(f'{r["slot"]}:{pn(r["p3"])}->{pn(r["p5"])}'
                                      for r in take))
    if unclear:
        print('left alone: ' + ', '.join(f'{r["slot"]}:{pn(r["p3"])}~{pn(r["p5"])}'
                                         for r in unclear))
    json.dump(rows, open(OUT, 'w'), indent=1)
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
