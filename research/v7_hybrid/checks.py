# -*- coding: utf-8 -*-
"""checks.py - three targeted checks.

A. Are S2/S3 exact slices of the two rendered WAVs (same synth)?
B. In the recording, are the phrase-end notes actually held long?
C. At slot 18 (98.59 s) does the recording carry A4 or B4?
D. Articulation: gap between a note's end and the next onset, in each line.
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
SONG = _os.path.join(_DATA, "song48k.f32")


def rd(p):
    w = wave.open(p, 'rb')
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def main():
    mix, sr = rd(MIX)
    print('A. exact slice test')
    for tag, (t0, t1) in (('S2', (28.57, 53.17)), ('S3', (56.62, 80.02))):
        w, _ = rd(ONE + rf'\1m34-2m03transcription_rhythm_{"v3b" if tag == "S2" else "v5"}.wav')
        seg = mix[int(t0 * sr):int(t1 * sr)]
        best = None
        for lag in range(0, len(w) - len(seg) + 1, 1):
            d = np.abs(w[lag:lag + len(seg)] - seg).max()
            if best is None or d < best[0]:
                best = (d, lag)
            if d < 1e-4:
                break
        print(f'   {tag}: len {len(seg) / sr:.3f}s  best max|diff| {best[0]:.2e}'
              f' at wav offset {best[1] / sr:.3f}s')

    print('\nB. phrase-end sustain in the recording (band energy, 523/659 Hz)')
    x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    SR = 48000
    BASE = 94.0
    for label, t_end, f0 in (('C5 long @21.52 clip (115.52 song)', 21.52, 523.25),
                             ('E5 long @24.39 clip (118.39 song)', 24.39, 659.26),
                             ('D5 long @22.93 clip (116.93 song)', 22.93, 587.33)):
        t = BASE + t_end
        i = int(t * SR)
        seg = x[i:i + int(1.6 * SR)]
        win = 2048
        env = []
        for k in range(0, len(seg) - win, 480):
            s = seg[k:k + win] * np.hanning(win)
            sp = np.abs(np.fft.rfft(s, win * 4))
            fr = np.fft.rfftfreq(win * 4, 1 / SR)
            sel = np.abs(1200 * np.log2(np.maximum(fr, 1e-9) / f0)) < 40
            env.append(float(sp[sel].max()) if sel.any() else 0.0)
        env = np.array(env)
        env = 20 * np.log10(env / (env.max() + 1e-12) + 1e-9)
        marks = [0, 0.22, 0.45, 0.7, 0.95, 1.2, 1.45]
        print(f'   {label}: ' + '  '.join(
            f'{m:.2f}s {env[min(int(m / 0.01), len(env) - 1)]:5.1f}dB' for m in marks))

    print('\nC. slot 18 (98.59 s): A4 (440 Hz) vs B4 (493.9 Hz)')
    t = 94.0 + 0.2373 + 18 * 0.24192
    i = int((t + 0.06) * SR)
    seg = x[i:i + 8192]
    sp = np.abs(np.fft.rfft(seg * np.hanning(8192), 8192 * 4))
    fr = np.fft.rfftfreq(8192 * 4, 1 / SR)
    sel = (fr > 300) & (fr < 700)
    idx = np.argsort(-sp[sel])[:10]
    print('   strongest partials 300-700 Hz:')
    for j in idx:
        f = fr[sel][j]
        print(f'     {f:7.1f} Hz  {20 * np.log10(sp[sel][j] + 1e-12):6.1f} dB'
              f'   (nearest note {round(69 + 12 * np.log2(f / 440))})')

    print('\nD. articulation: gap from each note end to the next onset')
    for tag, mid in (('v3b', ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'),
                     ('v5', ONE + r'\1m34-2m03transcription_rhythm_v5.mid')):
        notes, total = rw.midi_to_events(mid)
        # melody only: skip the bass by using the same split as final.py
        import mido
        m = mido.MidiFile(mid)
        tt = 0.0
        op = {}
        out = []
        for msg in m:
            tt += msg.time
            if msg.type == 'note_on' and msg.velocity > 0:
                op.setdefault(msg.note, []).append(tt)
            elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
                q = op.get(msg.note)
                if q:
                    out.append((q.pop(0), tt, msg.note))
        groups = {}
        for on, off, p in out:
            groups.setdefault(round(on, 4), []).append((on, off, p))
        mel = []
        for on in sorted(groups):
            g = sorted(groups[on], key=lambda z: z[2])
            if g[-1][2] >= 67:
                mel.append(g[-1])
        mel.sort()
        gaps = []
        for a, b in zip(mel, mel[1:]):
            gaps.append((b[0] - a[1]) * 1000)
        gaps = np.array(gaps)
        print(f'   {tag}: gap to next onset  min {gaps.min():+6.0f}  '
              f'median {np.median(gaps):+6.0f}  max {gaps.max():+6.0f} ms')
        print(f'        gaps < 5 ms (legato/overlap): {int((gaps < 5).sum())}/{len(gaps)}')
        print(f'        gaps 15-30 ms (clean break):  {int(((gaps >= 15) & (gaps <= 30)).sum())}/{len(gaps)}')


if __name__ == '__main__':
    main()
