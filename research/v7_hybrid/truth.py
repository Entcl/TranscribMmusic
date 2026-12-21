# -*- coding: utf-8 -*-
"""truth.py - which reading does the ORIGINAL recording actually support?

S1 of abc_orig_v3b_v5.wav is the recording itself (source song 94.00 s onward).
For every slot where v3b and v5 disagree, measure the harmonic salience of both
candidate pitches in the recording.  The recording is the ground truth, so this
tells us which transcription is more faithful, independent of theory.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import numpy as np

SONG = _os.path.join(_DATA, "song48k.f32")
SR = 48000
BASE = 94.0
P = 0.24192
T0 = 0.2373
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# slot -> (v3b pitch, v5 pitch); from slots.py, cleaned of bass-layer artefacts
DIFF = [
    (5, 81, 72), (6, 72, 74), (7, 74, 76), (8, 76, 72), (9, 72, 79),
    (12, 76, 74), (13, 74, 72), (17, 67, 69), (18, 69, 71), (26, 72, 67),
    (29, 81, 72), (41, 67, 79), (43, 72, 71), (44, 74, 72), (45, 76, 74),
    (51, 76, 72), (52, 76, 81), (53, 81, 72), (65, 67, 69), (66, 69, 71),
    (69, 76, 74), (74, 72, 67), (78, 79, 76), (79, 76, 74),
]


def pn(p):
    return f'{NAMES[p % 12]}{p // 12 - 1}'


def salience(x, t, pitch, win=8192, off=0.06):
    """Harmonic-template salience of one MIDI pitch at time t (48 kHz)."""
    f0 = 440.0 * 2 ** ((pitch - 69) / 12.0)
    i = int((t + off) * SR)
    seg = x[i:i + win].astype(np.float64)
    if seg.size < win:
        seg = np.pad(seg, (0, win - seg.size))
    sp = np.abs(np.fft.rfft(seg * np.hanning(win), win * 4))
    fr = np.fft.rfftfreq(win * 4, 1 / SR)
    tot = 0.0
    for k, amp in ((1, 1.0), (2, 0.55), (3, 0.35), (4, 0.2)):
        f = f0 * k
        if f > SR * 0.45:
            break
        sel = np.abs(1200 * np.log2(np.maximum(fr, 1e-9) / f)) < 25
        if sel.any():
            tot += amp * float(sp[sel].max())
    return tot


def main():
    x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    print(f'song {len(x) / SR:.2f}s   clip starts at {BASE:.2f}s')
    print(f"{'slot':>5} {'t':>7} {'v3b':>5} {'v5':>5}  {'v3b dB':>7} {'v5 dB':>7}"
          f"  {'winner':>6}  margin")
    print('-' * 66)
    w3 = w5 = tie = 0
    for k, p3, p5 in DIFF:
        t = BASE + T0 + k * P
        a = salience(x, t, p3)
        b = salience(x, t, p5)
        ref = max(a, b, 1e-12)
        da = 20 * np.log10(max(a / ref, 1e-9))
        db = 20 * np.log10(max(b / ref, 1e-9))
        if abs(da - db) < 1.5:
            win = 'tie'
            tie += 1
        elif a > b:
            win = 'v3b'
            w3 += 1
        else:
            win = 'v5'
            w5 += 1
        print(f'{k:5d} {t:7.3f} {pn(p3):>5} {pn(p5):>5}  {da:7.1f} {db:7.1f}'
              f'  {win:>6}  {abs(da - db):5.1f} dB')
    print(f'\nrecording supports  v3b: {w3}   v5: {w5}   tie: {tie}')


if __name__ == '__main__':
    main()
