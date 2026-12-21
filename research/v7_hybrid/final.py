# -*- coding: utf-8 -*-
"""final.py - the complete comparison behind "why does S2 feel better than S3".

Segments of abc_orig_v3b_v5.wav (measured, not assumed):
  S1  0.00 .. 26.20 s   the original recording (source song 96.00 s onward)
  S2 28.57 .. 53.17 s   render of v3b
  S3 56.62 .. 80.02 s   render of v5

All three renders come from render_wav.py's additive synth (verified: sample
NCC 1.0000 against re-rendering each MIDI), so timbre is held constant.  The
bass layer is byte-identical between v3b and v5.  Every audible difference is
therefore in the melody layer: which pitches, when, and for how long.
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
import render_wav as rw

ONE = _DATA
MIX = ONE + r'\abc_orig_v3b_v5.wav'
V3B_MID = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
V5_MID = ONE + r'\1m34-2m03transcription_rhythm_v5.mid'
SONG = _os.path.join(_DATA, "song48k.f32")

SR = 44100
P = 0.24192
T0 = 0.2373
BASE = 94.0
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
MEL_TOP_MIN = 67


def pn(p):
    return f'{NAMES[p % 12]}{p // 12 - 1}'


def rd(p):
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def notes_of(path):
    import mido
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


def split_v3b(path):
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
    """v5 melody = the notes that are not part of v3b's bass layer."""
    _, bass = split_v3b(V3B_MID)
    bset = {(round(o, 4), round(f, 4), p) for o, f, p in bass}
    mel = []
    for on, off, p in notes_of(V5_MID):
        if (round(on, 4), round(off, 4), p) not in bset:
            mel.append((on, off, p))
    return sorted(mel)


def env(x, sr, hop_s=0.01):
    hop = int(hop_s * sr)
    k = len(x) // hop
    return np.sqrt((x[:k * hop].reshape(k, hop) ** 2).mean(1))


# ---------------------------------------------------------------- onset flux
NFFT = 2048
FHOP = 256


def flux(x, sr, f0, f1):
    n = 1 + (len(x) - NFFT) // FHOP
    w = np.hanning(NFFT)
    fr = np.fft.rfftfreq(NFFT, 1 / sr)
    sel = (fr >= f0) & (fr <= f1)
    prev = None
    out = np.zeros(n)
    for i in range(n):
        mag = np.abs(np.fft.rfft(x[i * FHOP:i * FHOP + NFFT] * w))[sel]
        if prev is not None:
            out[i] = float(np.maximum(mag - prev, 0).sum())
        prev = mag
    return out


def peak_near(env_, t, sr, win=0.080):
    fps = sr / FHOP
    c = int(t * fps)
    h = int(win * fps)
    a, b = max(0, c - h), min(len(env_), c + h + 1)
    if b <= a:
        return None
    k = a + int(np.argmax(env_[a:b]))
    return k / fps


def main():
    print('=' * 78)
    print('1. WHAT THE THREE SEGMENTS ARE')
    print('=' * 78)
    mix, sr = rd(MIX)
    e = env(mix, sr)
    segs = {'S1': (0.0, 26.20), 'S2': (28.57, 53.17), 'S3': (56.62, 80.02)}
    for nm, (t0, t1) in segs.items():
        a, b = int(t0 / 0.01), int(t1 / 0.01)
        print(f'  {nm}: {t0:6.2f} .. {t1:6.2f} s  '
              f'(rms {20 * np.log10(np.sqrt((e[a:b] ** 2).mean()) + 1e-12):6.1f} dBFS)')

    print()
    print('=' * 78)
    print('2. THE TWO MELODY LINES')
    print('=' * 78)
    m3, b3 = split_v3b(V3B_MID)
    m5 = v5_melody()
    print(f'  v3b melody {len(m3)} notes, bass {len(b3)} notes')
    print(f'  v5  melody {len(m5)} notes, bass {len(b3)} notes (identical layer)')

    def stat(name, mel):
        ps = [x[2] for x in mel]
        ons = [x[0] for x in mel]
        dur = [x[1] - x[0] for x in mel]
        ioi = [ons[i + 1] - ons[i] for i in range(len(ons) - 1)]
        iv = [abs(ps[i + 1] - ps[i]) for i in range(len(ps) - 1)]
        dev = [abs(t - (T0 + round((t - T0) / P) * P)) for t in ons]
        mean = sum(dur) / len(dur)
        sd = (sum((d - mean) ** 2 for d in dur) / len(dur)) ** 0.5
        print(f'\n  --- {name} ---')
        print(f'    notes                {len(mel)}')
        print(f'    range                {pn(min(ps))} .. {pn(max(ps))}'
              f'  ({max(ps) - min(ps)} semitones)')
        print(f'    duration mean / sd   {mean * 1000:5.0f} / {sd * 1000:5.0f} ms'
              f'   CV {sd / mean:.2f}')
        print(f'    duration range       {min(dur) * 1000:5.0f} .. {max(dur) * 1000:5.0f} ms')
        print(f'    distinct durations   {len(set(round(d, 3) for d in dur))}')
        print(f'    notes >= 600 ms      {sum(1 for d in dur if d >= 0.6)}')
        print(f'    onset vs slot grid   mean {sum(dev) / len(dev) * 1000:5.1f} ms'
              f'   max {max(dev) * 1000:5.1f} ms')
        print(f'    mean |interval|      {sum(iv) / len(iv):5.2f} semitones')
        print(f'    steps <= 2           {sum(1 for x in iv if x <= 2)}/{len(iv)}')
        print(f'    leaps >= 5           {sum(1 for x in iv if x >= 5)}/{len(iv)}')
        print(f'    largest leap         {max(iv)} semitones')
        print(f'    repeated pitch       {sum(1 for x in iv if x == 0)}')
        return ps, ons, dur

    ps3, on3, du3 = stat('v3b (segment 2)', m3)
    ps5, on5, du5 = stat('v5  (segment 3)', m5)

    print()
    print('=' * 78)
    print('3. MELODY vs BASS: DOES THE RIGHT HAND LAND WITH THE LEFT?')
    print('=' * 78)
    bon = sorted(x[0] for x in b3)
    for nm, ons in (('v3b', [x[0] for x in m3]), ('v5', [x[0] for x in m5])):
        off = []
        for t in ons:
            d = min(bon, key=lambda b: abs(b - t))
            off.append((t - d) * 1000)
        off = np.array(off)
        same = int((np.abs(off) <= 12).sum())
        print(f'  {nm}: melody onset - nearest bass onset')
        print(f'      |offset| <= 12 ms : {same}/{len(off)}'
              f'   ({100 * same / len(off):.0f}% together)')
        print(f'      signed offsets     : mean {off.mean():+6.1f} ms  '
              f'median {np.median(off):+6.1f} ms  '
              f'p10 {np.percentile(off, 10):+6.1f}  p90 {np.percentile(off, 90):+6.1f}')

    print()
    print('=' * 78)
    print('4. RHYTHMIC FIDELITY: EACH LINE AGAINST THE REAL PERFORMANCE')
    print('=' * 78)
    song = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    n48 = int(len(mix) * 48000 / sr)
    mix48 = np.interp(np.arange(n48) * (sr / 48000), np.arange(len(mix)), mix).astype(np.float32)
    s1 = mix48[int(0.0 * 48000):int(26.2 * 48000)]
    mel_flux = flux(s1, 48000, 500, 1200)
    for nm, ons in (('v3b', [x[0] for x in m3]), ('v5', [x[0] for x in m5])):
        offs = []
        for t in ons:
            pk = peak_near(mel_flux, t, 48000, 0.070)
            if pk is not None:
                offs.append((pk - t) * 1000)
        offs = np.array(offs)
        print(f'  {nm}: transcription onset -> nearest melody attack in the recording')
        print(f'      mean {offs.mean():+6.1f} ms  median {np.median(offs):+6.1f} ms'
              f'  |offset|<=15 ms: {int((np.abs(offs) <= 15).sum())}/{len(offs)}')
        print(f'      spread (sd) {offs.std():5.1f} ms')

    print()
    print('=' * 78)
    print('5. PHRASE STRUCTURE')
    print('=' * 78)
    for nm, ons, ps in (('v3b', on3, ps3), ('v5', on5, ps5)):
        print(f'\n  {nm}: notes grouped by 3.0 s windows')
        for i in range(0, 27, 3):
            seg = [(t, p) for t, p in zip(ons, ps) if i <= t < i + 3]
            if seg:
                print(f'    {i:2d}-{i + 3:2d}s  ' +
                      ' '.join(f'{pn(p)}@{t - i:.2f}' for t, p in seg))

    print()
    print('=' * 78)
    print('6. HARMONY: chord under each melody note (C major, Dm-Em-F-G-Am)')
    print('=' * 78)
    table = {2: 'Dm', 4: 'Em', 5: 'F', 7: 'G', 9: 'Am', 0: 'C', 11: 'Bdim'}
    for nm, mel in (('v3b', m3), ('v5', m5)):
        ct = non = 0
        for t, off, p in mel:
            cur = None
            for bt, boff, bp in b3:
                if bt <= t + 1e-6:
                    cur = bp
            if cur is None:
                cur = b3[0][2]
            ch = table.get(cur % 12, '?')
            root = cur % 12
            third = (root + 4) % 12 if ch in ('C', 'F', 'G') else (root + 3) % 12
            fifth = (root + 7) % 12
            if p % 12 in (root, third, fifth):
                ct += 1
            else:
                non += 1
        print(f'  {nm}: {ct} chord tones, {non} non-chord tones'
              f'  ({100 * ct / len(mel):.0f}% chord tones)')


if __name__ == '__main__':
    main()
