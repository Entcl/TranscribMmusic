# -*- coding: utf-8 -*-
"""aud.py - audio analysis core for melody re-identification.

The source clip is a rigidly quantised render: every attack sits on one
grid with period ~0.24194 s (residual < 2 ms).  That lets us read the
pitches one slot at a time instead of chasing free-form onsets.

Pure numpy; no scipy/librosa.
"""
from __future__ import annotations

# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import json
from pathlib import Path

import numpy as np

WV = Path(_DATA)
OUT = Path(_HERE)
SR = 48000

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def pname(p: int) -> str:
    return f"{NAMES[p % 12]}{p // 12 - 1}"


def f0_of(p: int) -> float:
    return 440.0 * 2.0 ** ((p - 69) / 12.0)


def hz2midi(f):
    return 69.0 + 12.0 * np.log2(np.maximum(np.asarray(f, dtype=float), 1e-9) / 440.0)


# --------------------------------------------------------------------- audio
_x = None


def audio():
    global _x
    if _x is None:
        _x = np.fromfile(WV / "audio48k.f32", dtype="<f4").astype(np.float64)
    return _x


# ------------------------------------------------------------------ spectrum
def spectrum(center, win=8192, pad=8, x=None):
    """Zero-padded magnitude spectrum of a Hann window centred on `center`."""
    x = audio() if x is None else x
    a = int(round(center * SR)) - win // 2
    a = max(0, min(len(x) - win, a))
    seg = x[a:a + win] * np.hanning(win)
    n = win * pad
    return np.abs(np.fft.rfft(seg, n)), np.fft.rfftfreq(n, 1 / SR)


def find_peaks(sp, fr, fmin=40.0, fmax=8000.0, rel=0.0015):
    """Local maxima with parabolic interpolation. Returns (freqs, amps)."""
    m = sp.max()
    if m <= 0:
        return np.zeros(0), np.zeros(0)
    sel = np.where((fr >= fmin) & (fr <= fmax))[0]
    if len(sel) < 3:
        return np.zeros(0), np.zeros(0)
    fs, aa = [], []
    for i in sel[1:-1]:
        if sp[i] > sp[i - 1] and sp[i] >= sp[i + 1] and sp[i] >= rel * m:
            y0, y1, y2 = sp[i - 1], sp[i], sp[i + 1]
            den = y0 - 2 * y1 + y2
            d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            d = float(np.clip(d, -0.5, 0.5))
            fs.append(fr[i] + d * (fr[1] - fr[0]))
            aa.append(y1 - 0.25 * (y0 - y2) * d)
    return np.array(fs), np.array(aa)


# ------------------------------------------------------------------- attacks
def energy_env(hop=48, win=1024):
    """Short-time RMS at 1 ms resolution plus its time axis."""
    x = audio()
    n = (len(x) - win) // hop
    e = np.array([np.sqrt((x[i * hop:i * hop + win] ** 2).mean()) for i in range(n)])
    t = np.arange(n) * hop / SR
    return e, t


def onset_strength(e, smooth=5):
    le = np.log(e + 1e-6)
    d = np.diff(le, prepend=le[:1])
    d = np.maximum(d, 0.0)
    if smooth > 1:
        d = np.convolve(d, np.ones(smooth) / smooth, mode="same")
    return d


def detect_attacks(thresh=0.015, min_sep=0.070):
    e, t = energy_env()
    d = onset_strength(e)
    pk = []
    for i in range(3, len(d) - 3):
        if d[i] > d[i - 1] and d[i] >= d[i + 1] and d[i] > thresh:
            pk.append((t[i], d[i]))
    pk = np.array(pk)
    if len(pk) == 0:
        return np.zeros(0), np.zeros(0)
    order = np.argsort(-pk[:, 1])
    keep = []
    for i in order:
        ti = pk[i, 0]
        if all(abs(ti - k) > min_sep for k in keep):
            keep.append(ti)
    keep.sort()
    keep = np.array(keep)
    strength = np.array([pk[np.argmin(np.abs(pk[:, 0] - k)), 1] for k in keep])
    return keep, strength


def fit_grid(times, p_lo=0.2390, p_hi=0.2450, n_phase=400):
    """Circular-mean fit of a single period + phase. Returns (P, t0, R)."""
    times = np.asarray(times, dtype=float)
    best = (-1, None, None)
    for P in np.linspace(p_lo, p_hi, 1201):
        ph = (times / P) % 1.0
        ang = 2 * np.pi * ph
        Rm = abs(np.exp(1j * ang).mean())
        if Rm > best[0]:
            best = (Rm, P, None)
    Rm, P, _ = best
    # refine phase on the best period
    ph = (times / P) % 1.0
    ang = 2 * np.pi * ph
    mean_ang = np.angle(np.exp(1j * ang).mean())
    t0 = (mean_ang / (2 * np.pi)) * P
    if t0 < 0:
        t0 += P
    return P, t0, Rm


# ------------------------------------------------------------------- pitches
def pitch_salience(sp, fr, pmin=28, pmax=100, n_harm=16, fmax=8000.0):
    """Harmonic-sum salience; the fundamental must itself be a peak."""
    pf, pa = find_peaks(sp, fr)
    if len(pf) == 0:
        return {}
    o = np.argsort(pf)
    pf, pa = pf[o], pa[o]
    dfb = fr[1] - fr[0]
    amax = pa.max()
    out = {}
    for p in range(pmin, pmax + 1):
        f0 = f0_of(p)
        if f0 < 40 or f0 > fmax / 2:
            continue
        cents = 1200.0 * np.log2(np.maximum(pf, 1e-9) / f0)
        j = int(np.argmin(np.abs(cents)))
        if abs(cents[j]) > 60:
            continue
        if pa[j] < 0.03 * amax:
            continue
        tot = wsum = 0.0
        hits = 0
        nk = 0
        for k in range(1, n_harm + 1):
            f = k * f0
            if f > fmax:
                break
            nk += 1
            tol = max(0.013 * f, 1.6 * dfb)
            lo = np.searchsorted(pf, f - tol)
            hi = np.searchsorted(pf, f + tol)
            a = float(pa[lo:hi].max()) if hi > lo else 0.0
            if a > 0.02 * amax:
                hits += 1
            tot += (1.0 / k) * a
            wsum += 1.0 / k
        if wsum <= 0 or nk == 0:
            continue
        out[p] = (tot / wsum) * (hits / nk)
    return out


def top_voice(sp, fr, fmin_pitch=55, fmax_pitch=96, rel=0.10, **kw):
    """Highest scoring pitch that is a plausible top voice.

    Returns (pitch, score, ranking) or (None, 0, ranking).
    """
    s = pitch_salience(sp, fr, pmin=fmin_pitch, pmax=fmax_pitch, **kw)
    if not s:
        return None, 0.0, []
    ranked = sorted(s.items(), key=lambda kv: -kv[1])
    mx = ranked[0][1]
    for p, v in ranked:
        if v >= rel * mx:
            return p, v, ranked
    return ranked[0][0], ranked[0][1], ranked
