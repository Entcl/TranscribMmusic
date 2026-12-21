# -*- coding: utf-8 -*-
"""bassoff.py - is v3b's bass layer in phase with the recording?

The bass layer is copied unchanged into v5, so any phase error in it is shared
by both files.  This script measures it directly: detect bass attacks in the
recording (S1 of the mix) and compare them with v3b's bass onsets.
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
V3B_MID = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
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


def onsets(env, sr, ratio=0.08, gap_s=0.10):
    if env.max() <= 0:
        return []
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
    return [k / fps for k in idx]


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


def main():
    mix, sr = rd(MIX)
    s1 = mix[0:int(26.2 * sr)]
    env = flux(s1, sr, 55, 220)
    det = onsets(env, sr)
    print(f'detected {len(det)} bass attacks in the recording')

    _, b3 = split(V3B_MID)
    ons = sorted(b[0] for b in b3)
    d = np.array([(min(det, key=lambda t: abs(t - o)) - o) * 1000 for o in ons])
    print(f'v3b bass onset -> nearest detected bass attack')
    print(f'   mean {d.mean():+7.1f} ms  median {np.median(d):+7.1f} ms  sd {d.std():5.1f}')
    print(f'   |d|<=15 ms {100 * (np.abs(d) <= 15).mean():5.1f}%   '
          f'<=30 ms {100 * (np.abs(d) <= 30).mean():5.1f}%   '
          f'<=60 ms {100 * (np.abs(d) <= 60).mean():5.1f}%')
    hist, edges = np.histogram(d, bins=np.arange(-300, 320, 60))
    for h, e in zip(hist, edges[:-1]):
        print(f'   {e:+5.0f}..{e + 60:+5.0f} ms  {h:3d} {"#" * h}')

    # global best constant shift
    best = (-9, 0)
    for shift in np.arange(-0.30, 0.301, 0.002):
        hit = sum(1 for o in ons
                  if det and min(abs(t - (o + shift)) for t in det) <= 0.020)
        if hit > best[0]:
            best = (hit, shift)
    print(f'\nbest constant shift of the whole bass layer: {best[1] * 1000:+.0f} ms '
          f'({best[0]}/{len(ons)} onsets land on a real attack)')
    print(f'with no shift: {sum(1 for o in ons if min(abs(t - o) for t in det) <= 0.020)}'
          f'/{len(ons)}')

    # same test for the melody layer of each file
    m3, _ = split(V3B_MID)
    for nm, mel in (('v3b melody', m3),):
        o2 = sorted(m[0] for m in mel)
        best2 = (-9, 0)
        for shift in np.arange(-0.30, 0.301, 0.002):
            hit = sum(1 for o in o2
                      if min(abs(t - (o + shift)) for t in det) <= 0.020)
            if hit > best2[0]:
                best2 = (hit, shift)
        print(f'{nm}: best shift {best2[1] * 1000:+.0f} ms ({best2[0]}/{len(o2)})')


if __name__ == '__main__':
    main()
