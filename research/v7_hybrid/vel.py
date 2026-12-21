# -*- coding: utf-8 -*-
"""vel.py - velocity, and the audible consequence of the 222 ms articulation.

1. velocity distribution per layer
2. melody-layer loudness over time in each render (does it drop out?)
3. the 24 ms hand offset, measured on the rendered audio itself
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import sys
import wave

import numpy as np

sys.path.insert(0, _PROJ)
import mido

ONE = _DATA
V3B_MID = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
V5_MID = ONE + r'\1m34-2m03transcription_rhythm_v5.mid'
V3B_WAV = ONE + r'\1m34-2m03transcription_rhythm_v3b.wav'
V5_WAV = ONE + r'\1m34-2m03transcription_rhythm_v5.wav'
MEL_TOP_MIN = 67
P, T0 = 0.24192, 0.2373


def rd(p):
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def notes_with_vel(path):
    m = mido.MidiFile(path)
    t = 0.0
    op = {}
    out = []
    for msg in m:
        t += msg.time
        if msg.type == 'note_on' and msg.velocity > 0:
            op.setdefault(msg.note, []).append((t, msg.velocity))
        elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
            q = op.get(msg.note)
            if q:
                s, v = q.pop(0)
                out.append((s, t, msg.note, v))
    return sorted(out)


def main():
    print('1. velocity')
    for nm, path in (('v3b', V3B_MID), ('v5 ', V5_MID)):
        notes = notes_with_vel(path)
        groups = {}
        for on, off, p, v in notes:
            groups.setdefault(round(on, 4), []).append((on, off, p, v))
        mel, bass = [], []
        for on in sorted(groups):
            g = sorted(groups[on], key=lambda z: z[2])
            if g[-1][2] >= MEL_TOP_MIN:
                bass.extend(g[:-1])
                mel.append(g[-1])
            else:
                bass.extend(g)
        mv = np.array([x[3] for x in mel])
        bv = np.array([x[3] for x in bass])
        print(f'   {nm} melody: mean {mv.mean():5.1f}  sd {mv.std():4.1f}  '
              f'min {mv.min()}  max {mv.max()}  distinct {len(set(mv.tolist()))}')
        print(f'   {nm} bass  : mean {bv.mean():5.1f}  sd {bv.std():4.1f}  '
              f'min {bv.min()}  max {bv.max()}  distinct {len(set(bv.tolist()))}')

    print('\n2. melody-layer level over time (500-1200 Hz band, 100 ms frames)')
    for nm, path in (('v3b', V3B_WAV), ('v5 ', V5_WAV)):
        x, sr = rd(path)
        n = 2048
        hop = int(0.05 * sr)
        fr = np.fft.rfftfreq(n, 1 / sr)
        sel = (fr >= 500) & (fr <= 1200)
        lev = []
        for i in range(0, len(x) - n, hop):
            sp = np.abs(np.fft.rfft(x[i:i + n] * np.hanning(n)))
            lev.append(sp[sel].sum())
        lev = np.array(lev)
        db = 20 * np.log10(lev / (lev.max() + 1e-12) + 1e-9)
        # frames more than 12 dB below the local 0.6 s median = "hole"
        k = 12
        loc = np.array([np.median(db[max(0, i - k):i + k + 1]) for i in range(len(db))])
        holes = db < loc - 12
        print(f'   {nm}: mean {db.mean():6.1f} dB  sd {db.std():5.1f}  '
              f'frames >12 dB below local level: {100 * holes.mean():4.0f}%')
        print(f'        frames below -20 dB absolute: {100 * (db < -20).mean():4.0f}%')

    print('\n3. the 24 ms hand offset, on the rendered audio')
    for nm, path in (('v3b', V3B_WAV), ('v5 ', V5_WAV)):
        x, sr = rd(path)
        notes = notes_with_vel(V3B_MID if nm == 'v3b' else V5_MID)
        groups = {}
        for on, off, p, v in notes:
            groups.setdefault(round(on, 4), []).append((on, off, p, v))
        mel, bass = [], []
        for on in sorted(groups):
            g = sorted(groups[on], key=lambda z: z[2])
            if g[-1][2] >= MEL_TOP_MIN:
                bass.extend(g[:-1])
                mel.append(g[-1])
            else:
                bass.extend(g)
        # for each simultaneous pair, find the actual attack times in the render
        # by looking at the band envelope (bass 60-220, melody 500-1200)
        n = 1024
        hop = 32
        fr = np.fft.rfftfreq(n, 1 / sr)
        lo = (fr >= 60) & (fr <= 220)
        hi = (fr >= 500) & (fr <= 1200)
        envl, envh = [], []
        for i in range(0, len(x) - n, hop):
            sp = np.abs(np.fft.rfft(x[i:i + n] * np.hanning(n)))
            envl.append(sp[lo].sum())
            envh.append(sp[hi].sum())
        envl = np.array(envl)
        envh = np.array(envh)
        offs = []
        for o, f, p, v in mel:
            near = [bo for bo, bf, bp, bv in bass if abs(bo - o) <= 0.12]
            if not near:
                continue
            bo = min(near, key=lambda b: abs(b - o))
            c = int(o * sr / hop)
            h = int(0.05 * sr / hop)
            a, b = max(0, c - h), min(len(envl), c + h + 1)
            if b - a < 10:
                continue
            kl = a + int(np.argmax(envl[a:b]))
            kh = a + int(np.argmax(envh[a:b]))
            offs.append((kh - kl) * hop / sr * 1000)
        offs = np.array(offs)
        print(f'   {nm}: {len(offs)} simultaneous attacks, melody attack minus '
              f'bass attack  median {np.median(offs):+6.1f} ms  '
              f'mean {offs.mean():+6.1f}  sd {offs.std():5.1f}')


if __name__ == '__main__':
    main()
