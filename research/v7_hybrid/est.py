# -*- coding: utf-8 -*-
"""est.py - estimate the sounding pitch from the recording, independently.

Whitened log-frequency spectrum + harmonic sum.  Validated by running it on the
two existing transcriptions and checking which one it agrees with.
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
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
PGRID = np.arange(60.0, 90.0, 0.01)              # 1-cent pitch grid (MIDI)
LOGP = np.log2(440.0 * 2.0 ** ((PGRID - 69.0) / 12.0))


def pn(p):
    return f'{NAMES[int(round(p)) % 12]}{int(round(p)) // 12 - 1}'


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


def logspec(x, t, win=4096, off=0.035):
    i = int((BASE + t + off) * SR)
    if i < 0 or i + win > len(x):
        return None
    seg = x[i:i + win].astype(np.float64) * np.hanning(win)
    sp = np.abs(np.fft.rfft(seg, win * 4))
    fr = np.fft.rfftfreq(win * 4, 1 / SR)
    ok = fr > 50
    lf = np.log2(fr[ok])
    v = np.interp(LOGP, lf, sp[ok])
    # running median in log-frequency, then divide: flattens the spectral tilt
    w = 61
    pad = np.pad(v, w // 2, mode='edge')
    base = np.array([np.median(pad[k:k + w]) for k in range(len(v))])
    wh = v / (base + 1e-9)
    return np.maximum(wh, 0.0)


def score(spec, p, nh=6):
    s = 0.0
    for k in range(1, nh + 1):
        f = 440.0 * 2 ** ((p - 69) / 12.0) * k
        if f > 4000:
            break
        l = np.log2(f)
        sel = np.abs(LOGP - l) <= 0.035
        if sel.any():
            s += float(spec[sel].max()) / k ** 0.6
    return s


def estimate(spec, lo=62, hi=88):
    ps = np.arange(lo, hi + 1)
    sc = np.array([score(spec, p) for p in ps])
    order = np.argsort(-sc)
    best = int(ps[order[0]])
    # runner-up that is not the same pitch class a semitone/octave away
    second = None
    for j in order[1:]:
        q = int(ps[j])
        if abs(q - best) > 1 and abs(q - best) != 12:
            second = sc[j]
            break
    margin = 20 * np.log10((sc[order[0]] + 1e-12) / (second + 1e-12)) if second else 99.0
    return best, float(margin)


def main():
    x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    m3, _ = split(V3B)
    m5 = v5_melody()

    for nm, mel in (('v3b', m3), ('v5', m5)):
        agree = 0
        oct_ = 0
        rows = []
        for o, f, p in mel:
            spec = logspec(x, o)
            if spec is None:
                continue
            est, marg = estimate(spec)
            if est == p:
                agree += 1
            elif abs(est - p) == 12:
                oct_ += 1
            rows.append((o, p, est, marg))
        n = len(rows)
        print(f'{nm}: estimator agrees with the file {agree}/{n} '
              f'({100 * agree / n:.0f}%), octave-off {oct_}')
        conf = [r for r in rows if r[3] >= 6]
        okc = sum(1 for r in conf if r[2] == r[1])
        print(f'     on confident calls (margin >= 6 dB, {len(conf)}): '
              f'{okc}/{len(conf)} ({100 * okc / max(len(conf), 1):.0f}%)')

    # where the two files disagree, who does the estimator side with?
    def by_slot(mel):
        d = {}
        for o, f, p in mel:
            k = int(round((o - T0) / P))
            d.setdefault(k, []).append((o, f, p))
        return d

    s3, s5 = by_slot(m3), by_slot(m5)
    print(f'\nslots present in v3b only: {sorted(set(s3) - set(s5))}')
    print(f'slots present in v5  only: {sorted(set(s5) - set(s3))}')
    print(f'slots present in both   : {len(set(s3) & set(s5))}')


if __name__ == '__main__':
    main()
