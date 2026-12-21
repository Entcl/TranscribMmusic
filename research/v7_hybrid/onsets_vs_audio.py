# -*- coding: utf-8 -*-
"""onsets_vs_audio.py - are the transcribed onsets actually at attacks?

For each melody onset time t, compute the melody-band onset strength at t and
compare it with the best strength within +-120 ms.  A genuine attack should be
a local maximum: strength(t) close to max.  Also does the same for the bass
layer, which is shared by both files.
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


def strength_at(env, t, sr, off=0.0):
    i = int((t + off) * sr / HOP)
    i = min(max(i, 0), len(env) - 1)
    return env[i]


def peak_ratio(env, t, sr, win=0.12, off=0.0):
    c = int((t + off) * sr / HOP)
    h = int(win * sr / HOP)
    a, b = max(0, c - h), min(len(env), c + h + 1)
    if b <= a:
        return 0.0, 0.0
    here = env[min(max(c, 0), len(env) - 1)]
    mx = float(env[a:b].max())
    return (here / mx if mx > 0 else 0.0), mx


def main():
    mix, sr = rd(MIX)
    s1 = mix[0:int(26.2 * sr)]
    mel_env = flux(s1, sr, 500, 1200)
    bass_env = flux(s1, sr, 60, 220)

    m3, b3 = split(V3B_MID)
    m5 = v5_melody()

    print('melody onsets vs the recording\'s melody attacks')
    print(f"{'line':>5} {'n':>3} {'median t/peak':>14} {'>=0.8':>7} {'>=0.5':>7}"
          f" {'best +-120ms':>14}")
    for nm, mel in (('v3b', m3), ('v5', m5)):
        rs = []
        bests = []
        for o, f, p in mel:
            r, mx = peak_ratio(mel_env, o, sr)
            rs.append(r)
            # where is the true peak?
            c = int(o * sr / HOP)
            h = int(0.12 * sr / HOP)
            a, b = max(0, c - h), min(len(mel_env), c + h + 1)
            k = a + int(np.argmax(mel_env[a:b]))
            bests.append((k * HOP / sr - o) * 1000)
        rs = np.array(rs)
        bests = np.array(bests)
        print(f'{nm:>5} {len(rs):3d} {np.median(rs):14.2f} '
              f'{100 * (rs >= 0.8).mean():6.0f}% {100 * (rs >= 0.5).mean():6.0f}%'
              f'  mean {bests.mean():+6.1f} ms  sd {bests.std():5.1f}')

    print('\nbass onsets vs the recording\'s bass attacks (shared layer)')
    rs = []
    for o, f, p in b3:
        r, mx = peak_ratio(bass_env, o, sr)
        rs.append(r)
    rs = np.array(rs)
    print(f'  v3b bass: median ratio {np.median(rs):.2f}  '
          f'>=0.8 {100 * (rs >= 0.8).mean():.0f}%  >=0.5 {100 * (rs >= 0.5).mean():.0f}%')

    print('\nwhere the two lines sit relative to the recording\'s melody peaks')
    for nm, mel in (('v3b', m3), ('v5', m5)):
        rs = []
        for o, f, p in mel:
            r, _ = peak_ratio(mel_env, o, sr, win=0.05)
            rs.append(r)
        rs = np.array(rs)
        print(f'  {nm}: +-50 ms window  median {np.median(rs):.2f}  '
              f'>=0.8 {100 * (rs >= 0.8).mean():.0f}%')


if __name__ == '__main__':
    main()
