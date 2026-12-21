# -*- coding: utf-8 -*-
"""dbg.py - why does the estimator miss?"""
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
SONG = _os.path.join(_DATA, "song48k.f32")
SR = 48000
BASE = 94.0

x = np.fromfile(SONG, dtype='<f4').astype(np.float32)
print('len', len(x), '=', len(x) / SR, 's  min/max', x.min(), x.max())

# a known strong note: v3b 1.422 s A5 (81) -> song 95.422 s
for label, t, p in (('A5 @1.422', 1.422, 81), ('C5 @1.662', 1.662, 72),
                    ('E5 @24.385', 24.385, 76)):
    i = int((BASE + t + 0.035) * SR)
    seg = x[i:i + 4096].astype(np.float64) * np.hanning(4096)
    sp = np.abs(np.fft.rfft(seg, 4096 * 4))
    fr = np.fft.rfftfreq(4096 * 4, 1 / SR)
    sel = (fr > 200) & (fr < 1200)
    idx = np.argsort(-sp[sel])[:8]
    print(f'\n{label}  expected {440 * 2 ** ((p - 69) / 12):.1f} Hz')
    for j in idx:
        f = fr[sel][j]
        print(f'   {f:8.1f} Hz  {20 * np.log10(sp[sel][j] + 1e-12):6.1f} dB'
              f'  midi {69 + 12 * np.log2(f / 440):6.2f}')
