# -*- coding: utf-8 -*-
"""timeline.py - settle the definitive timeline of every layer.

Establishes, by measurement:
  * the grid the recording sits on (T0, P)
  * the global offset of v3b and of v5 relative to that grid, per layer
  * the true slot index of every melody note in both files
  * the melody correspondence between the two files

Writes timeline.json for the builder.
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
V3B = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
V5 = ONE + r'\1m34-2m03transcription_rhythm_v5.mid'
OUT = _os.path.join(_HERE, "timeline.json")
P, T0 = 0.24192, 0.2373
MEL_TOP_MIN = 67
NFFT = 2048
HOP = 128
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def pn(p):
    return f'{NAMES[int(p) % 12]}{int(p) // 12 - 1}'


def rd(p):
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def flux(x, sr, f0, f1):
    n = 1 + (len(x) - NFFT) // HOP
    w = np.hanning(NFFT)
    fr = np.fft.rfftfreq(NFFT, 1 / sr)
    sel = (fr >= f0) & (fr <= f1)
    prev = None
    out = np.zeros(n)
    for i in range(n):
        mag = np.abs(np.fft.rfft(x[i * HOP:i * HOP + NFFT] * w))[sel]
        if prev is not None:
            out[i] = float(np.maximum(mag - prev, 0).sum())
        prev = mag
    return out


def onsets(env, sr, ratio=0.10, gap_s=0.09):
    thr = env.max() * ratio
    fps = sr / HOP
    gap = int(gap_s * fps)
    idx = []
    i = 0
    while i < len(env):
        if env[i] > thr:
            j = i
            while j < len(env) and env[j] > thr:
                j += 1
            k = i + int(np.argmax(env[i:j]))
            if not idx or k - idx[-1] >= gap:
                idx.append(k)
            i = j
        else:
            i += 1
    return np.array([k / fps for k in idx])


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


def best_shift(times, attacks, lo=-0.40, hi=0.10, step=0.001, tol=0.020):
    """Shift that puts the most onsets on a detected attack."""
    best = (-1, 0.0)
    for s in np.arange(lo, hi + 1e-9, step):
        hit = sum(1 for o in times
                  if attacks.size and np.abs(attacks - (o + s)).min() <= tol)
        if hit > best[0]:
            best = (hit, s)
    # refine with the median residual of the surviving pairs
    s = best[1]
    res = []
    for o in times:
        if attacks.size:
            j = int(np.argmin(np.abs(attacks - (o + s))))
            if abs(attacks[j] - (o + s)) <= tol:
                res.append(attacks[j] - (o + s))
    if res:
        s = s + float(np.median(res))
    return best[0], s


def main():
    mix, srm = rd(MIX)
    s1 = mix[:int(26.2 * srm)]
    rec_mel = onsets(flux(s1, srm, 400, 1600), srm)
    rec_bas = onsets(flux(s1, srm, 55, 220), srm)
    print(f'recording attacks: melody {len(rec_mel)}, bass {len(rec_bas)}')
    ph = np.mod(rec_mel - T0, P)
    ph = np.minimum(ph, P - ph) * 1000
    print(f'  melody attacks vs grid: median {np.median(ph):.1f} ms, '
          f'<=10 ms {100 * (ph <= 10).mean():.0f}%')

    m3, b3 = split(V3B)
    m5, b5 = split(V5)
    print(f'\nv3b: melody {len(m3)}, bass {len(b3)}   '
          f'v5: melody {len(m5)}, bass {len(b5)}')

    print('\nglobal shift needed to land on the recording (negative = earlier)')
    rows = {}
    for tag, mel, bas in (('v3b', m3, b3), ('v5', m5, b5)):
        h1, s1m = best_shift([x[0] for x in mel], rec_mel)
        h2, s1b = best_shift([x[0] for x in bas], rec_bas)
        print(f'  {tag}: melody {s1m * 1000:+7.1f} ms ({h1}/{len(mel)} hits)   '
              f'bass {s1b * 1000:+7.1f} ms ({h2}/{len(bas)} hits)')
        rows[tag] = {'mel_shift': s1m, 'bass_shift': s1b,
                     'mel_hits': h1, 'bass_hits': h2}

    # use one shift per file: the melody's, since it has more notes
    for tag in ('v3b', 'v5'):
        sh = rows[tag]['mel_shift']
        print(f'\n{tag}: applying a single shift of {sh * 1000:+.1f} ms '
              f'to both hands')

    print('\ntrue slot of every melody note (slot = round((t - shift - T0)/P))')
    def slots(mel, sh):
        out = []
        for on, off, p, v in mel:
            k = int(round((on - sh - T0) / P))
            res = (on - sh - T0 - k * P) * 1000
            out.append({'k': k, 't': on, 't_true': on - sh, 'dur': off - on,
                        'pitch': p, 'vel': v, 'resid_ms': res})
        return out

    s3 = slots(m3, rows['v3b']['mel_shift'])
    s5 = slots(m5, rows['v5']['mel_shift'])
    r3 = np.array([x['resid_ms'] for x in s3])
    r5 = np.array([x['resid_ms'] for x in s5])
    print(f'  v3b residual to grid: median {np.median(r3):+6.1f}  sd {r3.std():5.1f}  '
          f'|r|<=15 {100 * (np.abs(r3) <= 15).mean():4.0f}%')
    print(f'  v5  residual to grid: median {np.median(r5):+6.1f}  sd {r5.std():5.1f}  '
          f'|r|<=15 {100 * (np.abs(r5) <= 15).mean():4.0f}%')

    d3 = {x['k']: x for x in s3}
    d5 = {x['k']: x for x in s5}
    both = sorted(set(d3) & set(d5))
    only3 = sorted(set(d3) - set(d5))
    only5 = sorted(set(d5) - set(d3))
    print(f'\n  slots in both {len(both)}, only v3b {len(only3)} {only3}')
    print(f'  only v5 {len(only5)} {only5}')

    print('\n  slot   v3b          v5           same?')
    for k in both:
        a, b = d3[k], d5[k]
        mark = '' if a['pitch'] == b['pitch'] else '   <-- differs'
        print(f'  {k:5d}  {pn(a["pitch"]):3s} {a["dur"] * 1000:5.0f}ms  '
              f'{pn(b["pitch"]):3s} {b["dur"] * 1000:5.0f}ms{mark}')

    json.dump({'T0': T0, 'P': P, 'shifts': rows, 'v3b_mel': s3, 'v5_mel': s5,
               'v3b_bass': [{'t': o, 'dur': f - o, 'pitch': p, 'vel': v}
                            for o, f, p, v in b3],
               'v5_bass': [{'t': o, 'dur': f - o, 'pitch': p, 'vel': v}
                           for o, f, p, v in b5],
               'rec_mel': rec_mel.tolist(), 'rec_bass': rec_bas.tolist()},
              open(OUT, 'w'), indent=1)
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
