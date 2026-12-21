# -*- coding: utf-8 -*-
"""shift2.py - choose the global shift by PITCH agreement, not onset presence.

Onset matching cannot tell a shift of +25 ms from one of -217 ms, because the
recording has an attack in most slots.  Pitch can: at the right shift the
labelled note is the strongest partial, at the aliased shift it is not.

For every candidate shift this reports the median margin (dB) by which the
labelled pitch beats the best competing chromatic pitch in the recording.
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


def spec(x, t, off=0.050):
    i = int((BASE + t + off) * SR)
    if i < 0 or i + WIN > len(x):
        return None
    seg = x[i:i + WIN].astype(np.float64) * np.hanning(WIN)
    sp = np.abs(np.fft.rfft(seg, WIN * 4))
    fr = np.fft.rfftfreq(WIN * 4, 1 / SR)
    return sp, fr


def band(sp, fr, p, cents=40):
    f = f_of(p)
    sel = np.abs(1200 * np.log2(np.maximum(fr, 1e-9) / f)) < cents
    return float(sp[sel].max()) if sel.any() else 0.0


def margin_at(x, t, p):
    s = spec(x, t)
    if s is None:
        return None
    sp, fr = s
    mine = band(sp, fr, p)
    best = 0.0
    for q in range(55, 90):
        if abs(q - p) <= 1:
            continue
        best = max(best, band(sp, fr, q))
    return 20 * np.log10((mine + 1e-12) / (best + 1e-12))


def score_shift(x, mel, shift, off=0.050):
    vals = []
    for on, off_t, p in mel:
        m = margin_at(x, on + shift, p, )
        if m is not None:
            vals.append(m)
    if not vals:
        return None
    v = np.array(vals)
    return {'shift': shift, 'n': len(v), 'median': float(np.median(v)),
            'mean': float(v.mean()), 'frac_pos': float((v > 0).mean()),
            'frac_6': float((v > 6).mean())}


def main():
    x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    m3, _ = split(V3B)
    m5, _ = split(V5)
    print(f'v3b melody {len(m3)}   v5 melody {len(m5)}\n')

    for tag, mel in (('v3b', m3), ('v5', m5)):
        print(f'{tag}: pitch agreement vs shift')
        rows = []
        for sh in np.arange(-0.28, 0.161, 0.004):
            r = score_shift(x, mel, sh)
            if r:
                rows.append(r)
        rows.sort(key=lambda r: r['median'], reverse=True)
        for r in rows[:6]:
            print(f'   shift {r["shift"] * 1000:+7.1f} ms  median {r["median"]:+6.2f} dB'
                  f'  mean {r["mean"]:+6.2f}  >0: {100 * r["frac_pos"]:4.0f}%'
                  f'  >6dB: {100 * r["frac_6"]:4.0f}%')
        # the aliased twins, explicitly
        print('   aliases of the best:')
        best = rows[0]['shift']
        for d in (-2, -1, 1, 2):
            tgt = best + d * P
            if -0.28 <= tgt <= 0.161:
                r = score_shift(x, mel, tgt)
                if r:
                    print(f'      {tgt * 1000:+7.1f} ms  median {r["median"]:+6.2f} dB'
                          f'  >0: {100 * r["frac_pos"]:4.0f}%')
        print()


if __name__ == '__main__':
    main()
