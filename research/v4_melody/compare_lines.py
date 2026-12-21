# -*- coding: utf-8 -*-
"""compare_lines.py - why does the old melody feel better than the new one?

Extracts the melody layer of v3b (the top note of every onset group) and of v5,
then compares the two as melodic lines: interval sizes, leaps, register span
and how often the line jumps between octaves.  Those are the properties that
make a line sound singable, and they are independent of whether the pitches are
"correct".
"""
from __future__ import annotations

# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

from pathlib import Path

import mido

ONE = Path(_DATA)
V3B = ONE / "1m34-2m03transcription_rhythm_v3b.mid"
V5 = ONE / "1m34-2m03transcription_rhythm_v5.mid"
MEL_TOP_MIN = 67

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def pn(p):
    return f"{NAMES[p % 12]}{p // 12 - 1}"


def notes_of(path):
    m = mido.MidiFile(path)
    t = 0.0
    op = {}
    out = []
    for msg in m:
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            op.setdefault(msg.note, []).append(t)
        elif msg.type == "note_off" or (msg.type == "note_on"
                                        and msg.velocity == 0):
            q = op.get(msg.note)
            if q:
                out.append((q.pop(0), t, msg.note))
    return sorted(out)


def melody_v3b(path):
    groups = {}
    for on, off, p in notes_of(path):
        groups.setdefault(round(on, 4), []).append((on, off, p))
    mel = []
    for on in sorted(groups):
        g = sorted(groups[on], key=lambda z: z[2])
        if g[-1][2] >= MEL_TOP_MIN:
            mel.append((g[-1][0], g[-1][2]))
    return mel


def melody_v5(path):
    """v5 melody = the notes that are not in v3b's bass layer."""
    bass = set()
    groups = {}
    for on, off, p in notes_of(V3B):
        groups.setdefault(round(on, 4), []).append((on, off, p))
    for on in sorted(groups):
        g = sorted(groups[on], key=lambda z: z[2])
        if g[-1][2] >= MEL_TOP_MIN:
            for x in g[:-1]:
                bass.add((round(x[0], 4), round(x[1], 4), x[2]))
        else:
            for x in g:
                bass.add((round(x[0], 4), round(x[1], 4), x[2]))
    out = []
    for on, off, p in notes_of(path):
        key = (round(on, 4), round(off, 4), p)
        if key not in bass:
            out.append((on, p))
    return out


def stats(name, mel):
    pitches = [p for _, p in mel]
    ivs = [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1)]
    abs_ivs = [abs(x) for x in ivs]
    leaps = [x for x in abs_ivs if x >= 5]
    oct_jumps = [x for x in abs_ivs if x >= 11]
    steps = [x for x in abs_ivs if x <= 2]
    print(f"--- {name} ---")
    print(f"  notes           {len(pitches)}")
    print(f"  range           {pn(min(pitches))} .. {pn(max(pitches))}"
          f"  span {max(pitches)-min(pitches)} semitones")
    print(f"  mean |interval| {sum(abs_ivs)/len(abs_ivs):.2f} semitones")
    print(f"  stepwise (<=2)  {len(steps)}/{len(abs_ivs)}"
          f"  ({100*len(steps)/len(abs_ivs):.0f}%)")
    print(f"  leaps (>=5)     {len(leaps)}/{len(abs_ivs)}"
          f"  ({100*len(leaps)/len(abs_ivs):.0f}%)")
    print(f"  octave+ jumps   {len(oct_jumps)}")
    print(f"  largest leap    {max(abs_ivs)} semitones")
    print(f"  line: {' '.join(pn(p) for p in pitches)}")
    print(f"  ivs : {' '.join(f'{x:+d}' for x in ivs)}")
    print()
    return dict(n=len(pitches), mean=sum(abs_ivs)/len(abs_ivs),
                leaps=len(leaps), octj=len(oct_jumps),
                span=max(pitches) - min(pitches), maxiv=max(abs_ivs),
                steps=len(steps), nint=len(abs_ivs))


def main():
    a = melody_v3b(V3B)
    b = melody_v5(V5)
    sa = stats("v3b  (old, you prefer this)", a)
    sb = stats("v5   (new, re-read from audio)", b)
    print("--- summary ---")
    print(f"{'':22} {'v3b':>10} {'v5':>10}")
    for k, label in (("n", "notes"), ("span", "range (semitones)"),
                     ("mean", "mean |interval|"), ("steps", "stepwise count"),
                     ("leaps", "leaps >=5"),
                     ("octj", "octave+ jumps"), ("maxiv", "largest leap")):
        print(f"{label:22} {sa[k]:>10} {sb[k]:>10}")


if __name__ == "__main__":
    main()
