# -*- coding: utf-8 -*-
"""grid2.py - where does v3b actually sit relative to the recording's attacks?

v3b was transcribed from the audio, so its onsets should follow the attacks.
The earlier "slot grid" test used the 0.24192 s grid, which v3b is NOT on.
Here we compare v3b's onsets to the recording's own melody-attack times
(detected by flux peaks in the 500-1200 Hz band), not to any grid.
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
V5_MID = ONE + r'\1m34-2m03transcription_rhythm_v5.mid'
MEL_TOP_MIN = 67
NFFT = 2048
HOP = 128
P, T0 = 0.24192, 0.2373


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


def onsets(env, sr, ratio=0.10, gap_s=0.10):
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


def v5_melody():
    _, bass = split(V3B_MID)
    bset = {(round(o, 4), round(f, 4), p) for o, f, p in bass}
    return sorted([n for n in notes_of(V5_MID)
                   if (round(n[0], 4), round(n[1], 4), n[2]) not in bset])


def main():
    mix, sr = rd(MIX)
    s1 = mix[0:int(26.2 * sr)]
    env = flux(s1, sr, 500, 1200)
    det = onsets(env, sr)
    print(f'detected {len(det)} melody attacks in the recording')
    m3, b3 = split(V3B_MID)
    m5 = v5_melody()

    for nm, mel in (('v3b', m3), ('v5', m5)):
        d = []
        for o, f, p in mel:
            d.append((min(det, key=lambda t: abs(t - o)) - o) * 1000)
        d = np.array(d)
        print(f'\n  {nm}: onset -> nearest detected attack')
        print(f'    mean {d.mean():+6.1f} ms   median {np.median(d):+6.1f} ms'
              f'   sd {d.std():5.1f} ms')
        print(f'    |d|<=15 ms {100 * (np.abs(d) <= 15).mean():5.1f}%'
              f'   <=30 ms {100 * (np.abs(d) <= 30).mean():5.1f}%'
              f'   <=60 ms {100 * (np.abs(d) <= 60).mean():5.1f}%')
        # distance to the 0.24192 grid, for reference
        g = [abs(o - (T0 + round((o - T0) / P) * P)) * 1000 for o, f, p in mel]
        print(f'    to 0.24192 s grid: median {np.median(g):5.1f} ms')

    print('\n--- how many of the recording\'s attacks does each line hit? ---')
    for nm, mel in (('v3b', m3), ('v5', m5)):
        ons = [o for o, f, p in mel]
        hit = sum(1 for t in det if min(abs(t - o) for o in ons) <= 0.02)
        print(f'  {nm}: {hit}/{len(det)} attacks have a transcribed note '
              f'within 20 ms')


if __name__ == '__main__':
    main()
