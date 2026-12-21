# -*- coding: utf-8 -*-
"""shift.py - the correct global shift, measured without slot aliasing.

The recording's attacks and v3b's onsets are both roughly one slot apart, so a
shift of one slot scores just as well as the true one.  Break the tie by
measuring the RESIDUAL after the shift: the true shift leaves a residual centred
on zero with small spread, an aliased one leaves a systematic bias.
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
MIX = ONE + r'\abc_orig_v3b_v5.wav'
V3B = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
V5 = ONE + r'\1m34-2m03transcription_rhythm_v5.mid'
P, T0 = 0.24192, 0.2373
MEL_TOP_MIN = 67
NFFT = 2048
HOP = 128


def rd(p):
    import wave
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


def onsets(env, sr, ratio=0.10, gap_s=0.09, delay=0.0):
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
    return np.array([k / fps + delay for k in idx])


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


def score(times, attacks, shift, tol=0.045):
    res = []
    for o in times:
        d = attacks - (o + shift)
        j = int(np.argmin(np.abs(d)))
        if abs(d[j]) <= tol:
            res.append(d[j])
    if len(res) < 10:
        return None
    res = np.array(res)
    return {'shift': shift, 'hits': len(res), 'bias': float(np.median(res)),
            'sd': float(res.std()),
            'absmed': float(np.median(np.abs(res)))}


def main():
    mix, srm = rd(MIX)
    s1 = mix[:int(26.2 * srm)]
    # the analysis window is 2048 samples and is placed at the frame START, so
    # every detected attack is reported early by half a window
    delay = (NFFT / 2) / srm
    print(f'detector half-window correction: {delay * 1000:.2f} ms')
    rec_mel = onsets(flux(s1, srm, 400, 1600), srm, delay=delay)
    rec_bas = onsets(flux(s1, srm, 55, 220), srm, delay=delay)
    print(f'recording: melody {len(rec_mel)} attacks, bass {len(rec_bas)}')

    m3, b3 = split(V3B)
    m5, b5 = split(V5)

    print('\ncandidate shifts (whole slots apart are aliases of each other):')
    for tag, arr, ref in (('v3b melody', [x[0] for x in m3], rec_mel),
                          ('v3b bass', [x[0] for x in b3], rec_bas),
                          ('v5 melody', [x[0] for x in m5], rec_mel),
                          ('v5 bass', [x[0] for x in b5], rec_bas)):
        rows = []
        for sh in np.arange(-0.36, 0.121, 0.002):
            r = score(arr, ref, sh)
            if r:
                rows.append(r)
        rows.sort(key=lambda r: (r['hits'], -abs(r['bias'])), reverse=True)
        print(f'\n  {tag}')
        shown = []
        for r in rows:
            if all(abs(r['shift'] - s) > 0.06 for s in shown):
                shown.append(r['shift'])
                print(f'    shift {r["shift"] * 1000:+7.1f} ms  hits {r["hits"]:3d}'
                      f'  bias {r["bias"] * 1000:+6.1f}  sd {r["sd"] * 1000:5.1f}'
                      f'  |med| {r["absmed"] * 1000:5.1f}')
            if len(shown) >= 4:
                break

    print('\nthe zero-bias solution (what the residual says is right):')
    for tag, arr, ref in (('v3b melody', [x[0] for x in m3], rec_mel),
                          ('v3b bass', [x[0] for x in b3], rec_bas),
                          ('v5 melody', [x[0] for x in m5], rec_mel),
                          ('v5 bass', [x[0] for x in b5], rec_bas)):
        rows = [score(arr, ref, sh) for sh in np.arange(-0.36, 0.121, 0.002)]
        rows = [r for r in rows if r]
        near0 = [r for r in rows if abs(r['shift']) <= 0.06]
        if near0:
            best = max(near0, key=lambda r: r['hits'])
            print(f'  {tag:12s} shift {best["shift"] * 1000:+7.1f} ms  '
                  f'hits {best["hits"]:3d}/{len(arr)}  bias {best["bias"] * 1000:+6.1f} ms  '
                  f'sd {best["sd"] * 1000:5.1f} ms')

    # also report each layer's phase relative to the recording's own grid
    ph = np.mod(rec_mel - T0, P)
    ph = np.minimum(ph, P - ph) * 1000
    print(f'\nrecording melody attacks vs the 0.24192 grid: median {np.median(ph):.1f} ms')
    s = (np.array([x[0] for x in m3]) - T0) / P
    s = (s - np.round(s)) * P * 1000
    print(f'v3b melody vs the same grid: median {np.median(s):+.1f} ms')
    s5 = (np.array([x[0] for x in m5]) - T0) / P
    s5 = (s5 - np.round(s5)) * P * 1000
    print(f'v5  melody vs the same grid: median {np.median(s5):+.1f} ms')


if __name__ == '__main__':
    main()
