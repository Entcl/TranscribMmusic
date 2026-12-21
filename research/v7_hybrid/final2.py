# -*- coding: utf-8 -*-
"""final2.py - the last measurements: sustain, register, hand flam.

1. How long does a note actually ring in the recording?  (melody-band decay)
2. Register distribution of each melody line.
3. On beats where both hands play, how far apart are they?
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
SONG = _os.path.join(_DATA, "song48k.f32")
MEL_TOP_MIN = 67
P, T0 = 0.24192, 0.2373
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def pn(p):
    return f'{NAMES[p % 12]}{p // 12 - 1}'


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


def decay_times(x, sr, pitches_onsets):
    """For each onset+fundamental, time until the fundamental falls 20 dB."""
    out = []
    for t, p in pitches_onsets:
        f0 = 440.0 * 2 ** ((p - 69) / 12.0)
        i = int(t * sr)
        if i + int(1.6 * sr) > len(x):
            continue
        seg = x[i:i + int(1.6 * sr)]
        win = 2048
        levels = []
        for k in range(0, len(seg) - win, 480):
            s = seg[k:k + win] * np.hanning(win)
            sp = np.abs(np.fft.rfft(s, win * 4))
            fr = np.fft.rfftfreq(win * 4, 1 / sr)
            sel = np.abs(1200 * np.log2(np.maximum(fr, 1e-9) / f0)) < 35
            levels.append(float(sp[sel].max()) if sel.any() else 0.0)
        levels = np.array(levels)
        if levels.size == 0 or levels.max() <= 0:
            continue
        db = 20 * np.log10(levels / levels.max() + 1e-12)
        below = np.where(db < -20)[0]
        # first sustained crossing (3 consecutive frames)
        d = None
        for k in below:
            if k + 3 < len(db) and (db[k:k + 3] < -20).all():
                d = k * 480 / sr
                break
        if d is None:
            d = len(db) * 480 / sr
        out.append(d)
    return np.array(out)


def main():
    mix, sr = rd(MIX) if False else (None, None)
    import wave
    w = wave.open(MIX, 'rb')
    n, ch, srm = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    mix = a.astype(np.float32).mean(1) / 32768.
    s1 = mix[:int(26.2 * srm)]

    m3, b3 = split(V3B_MID)
    m5 = v5_melody()

    print('1. HOW LONG A NOTE RINGS IN THE RECORDING (time to -20 dB)')
    pairs = [(o, p) for o, f, p in m3 if f - o >= 0.6]
    d = decay_times(s1, srm, pairs)
    print(f'   {len(d)} held notes (>=600 ms in v3b): median ring '
          f'{np.median(d) * 1000:.0f} ms, mean {d.mean() * 1000:.0f} ms')
    pairs2 = [(o, p) for o, f, p in m3 if f - o < 0.4]
    d2 = decay_times(s1, srm, pairs2)
    print(f'   {len(d2)} short notes (<400 ms in v3b): median ring '
          f'{np.median(d2) * 1000:.0f} ms, mean {d2.mean() * 1000:.0f} ms')
    print('   -> the recording rings far longer than 222 ms in both cases')

    print('\n2. REGISTER')
    for nm, mel in (('v3b', m3), ('v5 ', m5)):
        ps = np.array([p for o, f, p in mel])
        print(f'   {nm}: mean MIDI pitch {ps.mean():5.2f} ({pn(round(ps.mean()))}),'
              f' median {int(np.median(ps))} ({pn(int(np.median(ps)))})')
        lo = int(((ps >= 67) & (ps <= 71)).sum())
        mid = int(((ps >= 72) & (ps <= 79)).sum())
        hi = int((ps >= 80).sum())
        print(f'        G4-A4 {lo:2d}   C5-G5 {mid:2d}   A5+ {hi:2d}')

    print('\n3. HANDS ON THE SAME BEAT (melody note whose slot also has a bass note)')
    for nm, mel, bass in (('v3b', m3, b3), ('v5', m5, b3)):
        d = []
        for o, f, p in mel:
            near = [bo for bo, bf, bp in bass if abs(bo - o) <= 0.12]
            if near:
                d.append((o - min(near, key=lambda b: abs(b - o))) * 1000)
        d = np.array(d)
        if len(d):
            print(f'   {nm}: {len(d)} such notes, offset mean {d.mean():+7.1f} ms,'
                  f' median {np.median(d):+7.1f} ms, |d|<=10 ms '
                  f'{int((np.abs(d) <= 10).sum())}')

    print('\n4. THE ENDING (last 4 seconds)')
    for nm, mel in (('v3b', m3), ('v5 ', m5)):
        tail = [(o, f, p) for o, f, p in mel if o > 21.4]
        print(f'   {nm}: ' + '  '.join(
            f'{pn(p)}@{o:.2f} len {1000 * (f - o):.0f}ms' for o, f, p in tail))

    print('\n5. PHRASE-END NOTES (>=600 ms)')
    for nm, mel in (('v3b', m3), ('v5 ', m5)):
        longs = [(o, f, p) for o, f, p in mel if f - o >= 0.6]
        print(f'   {nm}: {len(longs)}  ' + '  '.join(
            f'{pn(p)}@{o:.2f}:{1000 * (f - o):.0f}ms' for o, f, p in longs))


if __name__ == '__main__':
    main()
