# -*- coding: utf-8 -*-
"""chromalocate.py - align by pitch class, not by loudness.

Chroma ignores timbre, level and octave, so it still finds the clip if the
recording was normalised or played on another instrument.  Each frame is a
12-bin pitch-class vector; the clip's chromagram is slid over the song's and
the mean cosine similarity is reported for the best offsets.
"""
from __future__ import annotations

# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import sys
from pathlib import Path

import numpy as np

W = Path(_HERE)
SR = 48000
WIN = 8192
HOP = 2400          # 50 ms frames


def chroma(x, win=WIN, hop=HOP, fmin=55.0, fmax=4000.0):
    n = 1 + (x.size - win) // hop
    idx = np.arange(win)
    w = np.hanning(win)
    fr = np.fft.rfftfreq(win, 1 / SR)
    sel = (fr >= fmin) & (fr <= fmax)
    f = fr[sel]
    midi = 69 + 12 * np.log2(f / 440.0)
    pc = np.mod(np.round(midi).astype(int), 12)
    out = np.zeros((n, 12))
    for i in range(n):
        seg = x[i * hop: i * hop + win].astype(np.float64)
        mag = np.abs(np.fft.rfft(seg * w))[sel]
        np.add.at(out[i], pc, mag ** 2)
    # normalise each frame
    nrm = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(nrm, 1e-12)


def main():
    song = np.fromfile(W / "song48k.f32", dtype="<f4")
    clip = np.fromfile(_os.path.join(_DATA, "audio48k.f32"),
                       dtype="<f4")
    print("computing song chroma ...")
    cs = chroma(song)
    print("computing clip chroma ...")
    cc = chroma(clip)
    print(f"song frames {cs.shape}  clip frames {cc.shape}")

    L = cc.shape[0]
    scores = []
    for s in range(cs.shape[0] - L):
        v = (cs[s:s + L] * cc).sum(1).mean()
        scores.append(v)
    scores = np.array(scores)
    order = np.argsort(-scores)
    picked = []
    for i in order:
        if all(abs(int(i) - j) >= 20 for j in picked):
            picked.append(int(i))
        if len(picked) >= 8:
            break
    print("\nbest offsets by chroma similarity:")
    for i in picked:
        t = i * HOP / SR
        print(f"   t={t:8.3f}s  ({int(t//60)}:{t%60:05.2f})  sim={scores[i]:.4f}")
    i0 = int(94.0 * SR / HOP)
    print(f"\nat 94.000s (1:34) -> sim={scores[i0]:.4f}")


if __name__ == "__main__":
    main()
