# -*- coding: utf-8 -*-
"""render_wav.py - render a MIDI file to a WAV you can play anywhere.

Pure numpy + stdlib `wave`; no ffmpeg, no soundfont, no fluidsynth.

Usage:
    python render_wav.py input.mid                 -> input.wav
    python render_wav.py input.mid out.wav
    python render_wav.py a.mid b.mid --ab          -> a.wav, b.wav + ab.wav
                                                    (a, 1 s gap, b)
"""
from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

SR = 44100


# ------------------------------------------------------------------ MIDI->sec
def midi_to_events(path):
    """Return (notes, total_seconds). notes = list of (t_on, t_off, pitch, vel)."""
    import mido

    mid = mido.MidiFile(path)
    t = 0.0
    notes = []
    open_notes = {}
    # iterating a MidiFile already converts delta ticks to seconds (tempo-aware)
    for msg in mid:
        t += msg.time
        if msg.type == "set_tempo":
            pass
        elif msg.type == "note_on" and msg.velocity > 0:
            open_notes.setdefault((msg.channel, msg.note), []).append((t, msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            if open_notes.get(key):
                t_on, vel = open_notes[key].pop(0)
                notes.append((t_on, t, msg.note, vel))
    total = max((n[1] for n in notes), default=0.0)
    return notes, total


# ------------------------------------------------------------------- synthesis
def tone(freq, dur, vel, sr=SR):
    """Additive tone with a fast attack and a smooth decay."""
    n = max(int(dur * sr), 8)
    t = np.arange(n) / sr
    out = np.zeros(n)
    # harmonic series; higher partials decay faster, like a struck string
    for k in range(1, 13):
        f = freq * k
        if f > sr * 0.45:
            break
        amp = 1.0 / (k ** 1.35)
        dec = np.exp(-t * (2.6 + 0.55 * k) / max(dur, 0.12))
        out += amp * dec * np.sin(2 * np.pi * f * t + 0.11 * k)
    # attack / release envelope to avoid clicks
    a = min(int(0.006 * sr), n)
    out[:a] *= np.linspace(0.0, 1.0, a)
    r = min(int(0.020 * sr), n)
    out[-r:] *= np.linspace(1.0, 0.0, r)
    return out * (vel / 127.0) ** 1.6


def render(notes, total, sr=SR, tail=1.2):
    n = int((total + tail) * sr)
    buf = np.zeros(n)
    for t_on, t_off, pitch, vel in notes:
        f = 440.0 * 2.0 ** ((pitch - 69) / 12.0)
        d = max(t_off - t_on, 0.03)
        seg = tone(f, d, vel, sr)
        i = int(t_on * sr)
        j = min(i + len(seg), n)
        buf[i:j] += seg[: j - i]
    peak = np.abs(buf).max()
    if peak > 0:
        buf = buf / peak * 0.89
    return buf


def write_wav(path, mono, sr=SR):
    data = np.clip(mono, -1.0, 1.0)
    pcm = (data * 32767.0).astype("<i2")
    stereo = np.repeat(pcm[:, None], 2, axis=1).ravel()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(stereo.tobytes())


def convert(mid_path, wav_path=None):
    mid_path = Path(mid_path)
    wav_path = Path(wav_path) if wav_path else mid_path.with_suffix(".wav")
    notes, total = midi_to_events(mid_path)
    buf = render(notes, total)
    write_wav(wav_path, buf)
    print(f"{mid_path.name}: {len(notes)} notes, {total:.3f}s "
          f"-> {wav_path.name} ({wav_path.stat().st_size} bytes)")
    return wav_path


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ab = "--ab" in sys.argv
    if not args:
        print(__doc__)
        sys.exit(0)
    if ab and len(args) >= 2:
        a = convert(args[0])
        b = convert(args[1])
        na, ta = midi_to_events(args[0])
        nb, tb = midi_to_events(args[1])
        ba, bb = render(na, ta), render(nb, tb)
        gap = np.zeros(int(1.0 * SR))
        combo = np.concatenate([ba, gap, bb])
        peak = np.abs(combo).max()
        if peak > 0:
            combo = combo / peak * 0.89
        out = Path(args[0]).with_name("ab_compare.wav")
        write_wav(out, combo)
        print(f"A/B -> {out}  (A={Path(args[0]).name}, gap 1s, B={Path(args[1]).name})")
    elif len(args) >= 2:
        convert(args[0], args[1])
    else:
        convert(args[0])
