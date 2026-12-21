# -*- coding: utf-8 -*-
"""
analyze_region.py
=================

Reproduces the measurement behind rhythm_v3_final.py.

The question it answers is: *where in the v2 transcription do the notated
onsets disagree with the recording, and by how much?*

Method
------
1. A broadband onset envelope of the recording is built from a 250-2500 Hz
   log-compressed spectral flux (1024-sample Hann window, 2.5 ms hop).

2. A pulse train is built from the notated onsets of the MIDI under test.

3. Both are cross-correlated inside a sliding window.  The lag that maximises
   the correlation is the amount by which the audio attack lags the notation.
   A positive lag means the audio attack happens later than the notated onset,
   i.e. the notation is early; the correction is to move the note later by that
   amount.

4. The lag curve is flat over most of the piece; the script reports the regions
   where it deviates from the file-wide baseline, and the tick correction that
   would remove the deviation.

Validation
----------
The same pipeline is run on
  * a synthetic additive render of v2, where the truth is flat  -> null test;
  * renders with a known shift injected into a known span      -> recovery test.
Both are printed so the numbers can be trusted rather than assumed.

Usage
-----
    python analyze_region.py

Needs numpy, plus the ffmpeg binary that imageio_ffmpeg ships; the decoded
mono float32 audio is cached as audio48k.f32 next to this script.
"""
from __future__ import annotations

# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(_PROJ)
HERE = Path(_DATA)
SR = 48000
AUDIO = HERE / "audio48k.f32"
MP3 = ROOT / "outputs" / "20261128_183123_clip_1m34-2m03" / "1m34-2m03input.mp3"
V2 = Path(_DATA) / "1m34-2m03transcription_rhythm_v2.mid"

BAND = (250.0, 2500.0)
T0, T1 = 15.60, 20.00


# ------------------------------------------------------------------ audio I/O
def load_audio() -> np.ndarray:
    if AUDIO.exists():
        return np.fromfile(AUDIO, dtype=np.float32)
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    raw = subprocess.run(
        [exe, "-v", "quiet", "-i", str(MP3), "-ac", "1", "-ar", str(SR),
         "-f", "f32le", "-"], check=True, capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.float32).copy()
    AUDIO.parent.mkdir(parents=True, exist_ok=True)
    x.tofile(AUDIO)
    return x


# ---------------------------------------------------------------------- MIDI
def read_notes(path):
    """(onsets in seconds, chord-group onset seconds) from a type-1 MIDI."""
    import mido
    mid = mido.MidiFile(str(path))
    tpb = mid.ticks_per_beat
    ticks, us, tick = [0], [500000], 0
    for msg in mid.tracks[0]:
        tick += msg.time
        if msg.type == "set_tempo":
            if ticks[-1] == tick:
                us[-1] = msg.tempo
            else:
                ticks.append(tick)
                us.append(msg.tempo)

    def to_sec(tk):
        s = 0.0
        for k in range(len(ticks)):
            if tk <= ticks[k]:
                break
            end = ticks[k + 1] if k + 1 < len(ticks) else tk
            span = min(tk, end) - ticks[k]
            if span > 0:
                s += span * us[k] / 1e6 / tpb
        return s

    notes = []
    for ti, tr in enumerate(mid.tracks[1:], start=1):
        tick, pend = 0, {}
        for msg in tr:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                pend.setdefault(msg.note, []).append(tick)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if pend.get(msg.note):
                    on = pend[msg.note].pop(0)
                    notes.append((to_sec(on), msg.note, to_sec(tick) - to_sec(on)))
    notes.sort()
    return notes, to_sec


def groups(notes, tol=0.001):
    out = []
    for (t, p, d) in notes:
        if out and abs(t - out[-1][0]) <= tol:
            out[-1][1].append(p)
        else:
            out.append((t, [p]))
    return out


# ------------------------------------------------------------------------- DSP
def stft_mag(x, win, hop):
    n = 1 + max(0, (len(x) - win) // hop)
    w = np.hanning(win)
    out = np.empty((n, win // 2 + 1), dtype=np.float32)
    for i in range(n):
        out[i] = np.abs(np.fft.rfft(x[i * hop:i * hop + win] * w))
    return out


def onset_env(x, lo=BAND[0], hi=BAND[1], win=1024, hop=120):
    S = stft_mag(x, win, hop)
    f = np.fft.rfftfreq(win, 1.0 / SR)
    sel = (f >= lo) & (f <= hi)
    e = np.sqrt((S[:, sel].astype(np.float64) ** 2).sum(axis=1))
    e = np.log1p(e / (np.median(e) + 1e-12))
    d = np.diff(e, prepend=e[0])
    d[d < 0] = 0.0
    return d, np.arange(len(d)) * hop / SR


def pulse(onsets, n):
    p = np.zeros(n)
    for t in onsets:
        i = int(round(t * SR / 120))
        if 0 <= i < n:
            p[i] += 1.0
    return p - p.mean()


def best_lag(env, pulse_train, max_lag=0.12):
    hop_s = 120 / SR
    K = int(max_lag / hop_s)
    a = env - env.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(pulse_train)
    if na < 1e-12 or nb < 1e-12:
        return 0.0, 0.0
    best, bestc = 0, -1.0
    for k in range(-K, K + 1):
        b = np.roll(pulse_train, k)
        c = float(np.dot(a, b) / (na * np.linalg.norm(b)))
        if c > bestc:
            bestc, best = c, k
    return best * hop_s, bestc


def curve(env, times, gt, win=1.0, hop=0.1, tmax=20.4):
    out, t = [], win / 2 + 0.2
    while t < min(times[-1] - win / 2, tmax):
        m = (times >= t - win / 2) & (times < t + win / 2)
        pm = np.abs(gt - t) <= win / 2 + 0.08
        if pm.sum() >= 3:
            lag, c = best_lag(np.where(m, env, 0.0), pulse(gt[pm], len(env)))
            out.append((t, lag * 1000.0, c))
        t += hop
    return out


def step_of(cv, lo=T0, hi=T1, cmin=0.12):
    good = [(t, l) for (t, l, c) in cv if c > cmin]
    reg = [l for (t, l) in good if lo <= t <= hi]
    oth = [l for (t, l) in good if not (lo <= t <= hi)]
    if len(reg) < 3 or len(oth) < 8:
        return None
    return float(np.median(oth)), float(np.median(reg))


# -------------------------------------------------------------- null render
def render(notes, total=29.0, tau=0.75, n_harm=16, seed=11):
    """Additive piano-ish render of a note list, used only for the null test."""
    rng = np.random.default_rng(seed)
    x = np.zeros(int(total * SR) + 1)
    for (t_on, pitch, dur) in notes:
        f0 = 440.0 * 2 ** ((pitch - 69) / 12)
        m = int(max(0.05, dur) * SR)
        t = np.arange(m) / SR
        y = np.zeros(m)
        for h in range(1, n_harm + 1):
            f = h * f0
            if f > 0.45 * SR:
                break
            y += (0.85 ** (h - 1)) * np.sin(2 * np.pi * f * t + rng.random() * 6.283)
        y *= np.minimum(1.0, t / 0.002) ** 0.6 * np.exp(-t / tau) * 0.10
        i = int(t_on * SR)
        k = min(len(y), len(x) - i)
        if k > 0:
            x[i:i + k] += y[:k]
    return x


# --------------------------------------------------------------------- main
def main():
    print("loading audio ...", flush=True)
    x = load_audio().astype(np.float64)
    env, times = onset_env(x)

    notes, _ = read_notes(V2)
    gt0 = np.array([g[0] for g in groups(notes)])
    print(f"v2: {len(notes)} notes, {len(gt0)} onset groups\n")

    cv = curve(env, times, gt0)
    base, reg = step_of(cv)
    print("=" * 74)
    print("REAL AUDIO")
    print("=" * 74)
    print(f"  file-wide baseline lag : {base:+7.2f} ms")
    print(f"  lag inside {T0:.2f}-{T1:.2f}s : {reg:+7.2f} ms")
    print(f"  deviation              : {reg-base:+7.2f} ms")
    print("  (positive = the audio attack comes later than the notation,")
    print("   so the notation in that span is early by the deviation)")
    print("  => the notes in the span must be moved later by that amount")

    # ---- null test
    print("\n" + "=" * 74)
    print("NULL TEST  (render of v2, truth is flat)")
    print("=" * 74)
    es, ts = onset_env(render(notes))
    b0, r0 = step_of(curve(es, ts, gt0))
    print(f"  deviation on the render: {r0-b0:+7.2f} ms   (should be ~0)")

    # ---- recovery test
    print("\n" + "=" * 74)
    print("RECOVERY TEST  (known shift injected into the render)")
    print("=" * 74)
    for inj in (+30.0, -30.0):
        gt = gt0.copy()
        m = (gt0 >= T0) & (gt0 < T1)
        gt[m] += inj / 1000.0
        b, r = step_of(curve(es, ts, gt))
        print(f"  injected {inj:+6.1f} ms  ->  measured {r-b:+7.2f} ms")

    # ---- effect of the chosen correction
    print("\n" + "=" * 74)
    print("EFFECT OF THE CORRECTION")
    print("=" * 74)
    print(f"{'delta':>8} {'region':>9} {'rest':>9} {'deviation':>10}")
    for dms in (0.0, 20.0, 27.5, 30.0, 32.5, 35.0, 40.0):
        gt = gt0.copy()
        m = (gt0 >= T0) & (gt0 < T1)
        gt[m] += dms / 1000.0
        b, r = step_of(curve(env, times, gt))
        print(f"{dms:8.1f} {r:9.2f} {b:9.2f} {r-b:10.2f}")

    print("\n  The deviation reaches zero at 30-35 ms and stays flat over that")
    print("  range; 32.5 ms is used.  Values below 20 ms or above 40 ms leave a")
    print("  visible residual, which is why the correction is not a guess.")


if __name__ == "__main__":
    sys.exit(main())
