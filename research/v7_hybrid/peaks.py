# -*- coding: utf-8 -*-
"""peaks.py - track the spectral peaks through the first phrase.

Prints, every 20 ms, the strongest partials in the 200-1200 Hz band, converted
to MIDI note numbers, so the actual melodic motion is visible.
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
WIN = 8192


def midi_of(f):
    return 69 + 12 * np.log2(f / 440.0)


def main():
    x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
    print('t(s) | strongest partials 200-1400 Hz  (Hz / MIDI)')
    for k in range(0, 60):
        t = 0.95 + k * 0.05
        i = int((BASE + t) * SR)
        seg = x[i:i + WIN].astype(np.float64) * np.hanning(WIN)
        sp = np.abs(np.fft.rfft(seg, WIN * 4))
        fr = np.fft.rfftfreq(WIN * 4, 1 / SR)
        sel = (fr > 200) & (fr < 1400)
        sps = sp[sel]
        frs = fr[sel]
        # local maxima only
        peaks = []
        for j in range(2, len(sps) - 2):
            if sps[j] > sps[j - 1] and sps[j] >= sps[j + 1]:
                peaks.append((sps[j], frs[j]))
        peaks.sort(reverse=True)
        top = peaks[:5]
        mx = top[0][0] if top else 1
        line = '  '.join(f'{f:6.1f}/{midi_of(f):5.1f}({20 * np.log10(v / mx):+5.1f})'
                         for v, f in top)
        print(f'{t:5.2f} | {line}')


if __name__ == '__main__':
    main()
