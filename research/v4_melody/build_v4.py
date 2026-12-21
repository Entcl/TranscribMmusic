# -*- coding: utf-8 -*-
"""build_v4.py - rewrite the four melody phrases, keep the bass untouched.

The bass/inner voice of v3b (every note with pitch <= A4) is copied through
byte-identically: same pitch, velocity, tick positions.  Only the melody layer
(pitch >= C5 in v3b) is removed and replaced by the re-identified line, placed
on the audio's own 0.24192 s grid.

Timing uses v3b's existing tempo map, so bass seconds are unchanged.
"""
from __future__ import annotations

# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import sys
from pathlib import Path

import mido

SRC = Path(_os.path.join(_DATA, "1m34-2m03transcription_rhythm_v3b.mid"))
DST = Path(_os.path.join(_DATA, "1m34-2m03transcription_rhythm_v4.mid"))
DST_B = Path(_os.path.join(_DATA, "1m34-2m03transcription_rhythm_v4b.mid"))
DST_5 = Path(_os.path.join(_DATA, "1m34-2m03transcription_rhythm_v5.mid"))
DST_6 = Path(_os.path.join(_DATA, "1m34-2m03transcription_rhythm_v6.mid"))

P = 0.24192
T0 = 0.2373
MEL_TOP_MIN = 67      # a group's top note counts as melody only from G4 up


def slot_t(k):
    return T0 + k * P


# ---------------------------------------------------------------- tempo map
def tempo_segments(mid):
    """[(tick, seconds, tempo)] from the conductor track."""
    segs = []
    tick = 0
    sec = 0.0
    tempo = 500000
    for tr in mid.tracks:
        for msg in tr:
            tick += msg.time
            if msg.type == "set_tempo":
                segs.append((tick, sec, tempo))
                tempo = msg.tempo
    # rebuild properly: walk merged order
    return segs


def build_time_map(mid):
    """Sorted [(tick, seconds)] at every tempo change, plus ticks_per_beat."""
    evs = []
    for tr in mid.tracks:
        tick = 0
        for msg in tr:
            tick += msg.time
            if msg.type == "set_tempo":
                evs.append((tick, msg.tempo))
    evs.sort()
    pts = [(0, 0.0, 500000)]
    tick, sec, tempo = 0, 0.0, 500000
    for t, tempo_new in evs:
        sec += mido.tick2second(t - tick, mid.ticks_per_beat, tempo)
        tick, tempo = t, tempo_new
        pts.append((tick, sec, tempo))
    return pts


def ticks_for_time(pts, tpb, t):
    """Invert the tempo map: seconds -> ticks."""
    for i in range(len(pts) - 1):
        t0, s0, tempo = pts[i]
        t1, s1, _ = pts[i + 1]
        if s0 <= t < s1:
            return int(round(t0 + mido.second2tick(t - s0, tpb, tempo)))
    t0, s0, tempo = pts[-1]
    return int(round(t0 + mido.second2tick(t - s0, tpb, tempo)))


# --------------------------------------------------------------- the melody
# slot -> (pitch, length in slots).  A phrase's last note holds into its rest.
MELODY = [
    # phrase 1  C A C D E C G E D C G A B C D E D  ——  C
    (3, 72, 1), (4, 81, 1), (5, 72, 1), (6, 74, 1), (7, 76, 1), (8, 72, 1),
    (9, 79, 1), (11, 76, 1), (12, 74, 1), (13, 72, 1), (16, 79, 1),
    (17, 69, 1), (18, 71, 1), (19, 72, 1), (20, 74, 1), (21, 76, 1),
    (23, 74, 1.2), (25, 72, 1.6),
    # phrase 2  C A C D E C G E D C G A B C D E D C E
    (27, 72, 1), (28, 81, 1), (29, 72, 1), (31, 74, 1), (32, 76, 1),
    (33, 72, 1), (35, 79, 1), (36, 76, 1), (37, 74, 1), (40, 72, 1),
    (41, 79, 1), (42, 69, 1), (43, 71, 1), (44, 72, 1), (45, 74, 1),
    (47, 76, 1), (49, 74, 1), (50, 76, 1.4),
    # phrase 3  C A C D E C G E D C G A B C D E D C
    (51, 72, 1), (52, 81, 1), (53, 72, 1), (55, 74, 1), (56, 76, 1),
    (57, 72, 1), (59, 79, 1), (60, 76, 1), (61, 74, 1), (63, 72, 1),
    (64, 79, 1), (65, 69, 1), (66, 71, 1), (67, 72, 1), (69, 74, 1),
    (71, 76, 1), (73, 72, 1.6),
    # phrase 4  A G E D C D E  ——  C D E G
    (75, 81, 1), (77, 79, 1), (78, 76, 1), (79, 74, 1), (81, 72, 1),
    (83, 74, 1), (85, 76, 1.3),
    (87, 72, 1.4), (93, 74, 1.4), (99, 76, 1.4), (105, 79, 2.4),
]

# Variant B: identical except phrase 1's A and G drop an octave, which is the
# reading the user hears.  Only slots 4, 9 and 16 differ from MELODY.
MELODY_B = [(k, (p - 12 if (k in (4, 9, 16)) else p), ln)
            for k, p, ln in MELODY]

# Variant 5: the octave reading the piano actually supports.
#   slot 4  A5  (880 Hz jumps +28 dB at the onset, A4 only +1.6 dB: struck)
#   slot 9  G5  (786 Hz dominates; G3/G4 sit 32-39 dB below it)
#   slot 16 G4  (392 Hz is the strongest partial and the note is struck; a G5
#                would need 784 Hz on top of it, which is 7 dB weaker)
# So only slot 16 changes against v4.
MELODY_V5 = [(k, (p - 12 if k == 16 else p), ln) for k, p, ln in MELODY]

# Variant 6: v5 plus the opening C of phrases 1-3 raised an octave.
# Slot 3/27/51 read 1046 Hz strongest with 2093 present and 1570 absent
# (-40 dB), whereas the four known-C5 slots show 523 strongest, 1570 at -8 dB
# and 2093 at -15 dB.  So the opening note is C6, not C5.
V6_RAISE = {3, 27, 51}
MELODY_V6 = [(k, (p + 12 if k in V6_RAISE else (p - 12 if k == 16 else p)), ln)
             for k, p, ln in MELODY]


def build(src, dst, melody):
    mid = mido.MidiFile(src)
    pts = build_time_map(mid)
    tpb = mid.ticks_per_beat
    print(f"tempo segments {len(pts)}  tpb {tpb}")

    # ---- split v3b into layers.
    # v3b's melody is the TOP note of each onset group; every other note is the
    # bass/inner voice and must survive untouched.  Splitting by pitch alone is
    # wrong because the melody legitimately reaches down to G4/A4.
    keep = []            # (tick_on, tick_off, pitch, vel)  bass/inner, unchanged
    dropped = []         # melody notes being replaced
    tick = 0
    openn = {}
    allnotes = []
    for msg in mid.tracks[1]:
        tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            openn.setdefault(msg.note, []).append((tick, msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            q = openn.get(msg.note)
            if q:
                on, vel = q.pop(0)
                allnotes.append((on, tick, msg.note, vel))
    groups = {}
    for on, off, p, v in allnotes:
        groups.setdefault(on, []).append((on, off, p, v))
    for on in sorted(groups):
        g = sorted(groups[on], key=lambda z: z[2])
        if g[-1][2] >= MEL_TOP_MIN:
            # top note is the melody line; the rest is bass/inner
            keep.extend(g[:-1])
            dropped.append(g[-1])
        else:
            # bass-only group (D3 / A3 / E3 / F3 pedals): keep everything
            keep.extend(g)
    print(f"bass kept {len(keep)}  melody dropped {len(dropped)}")
    assert len(keep) + len(dropped) == len(allnotes)

    # ---- new melody notes, placed on the audio grid
    added = []
    for k, pitch, ln in melody:
        t_on = slot_t(k)
        t_off = slot_t(k + ln) - 0.020        # small gap, keeps the line legible
        added.append((ticks_for_time(pts, tpb, t_on),
                      ticks_for_time(pts, tpb, t_off),
                      pitch, 100))
    print(f"melody added {len(added)}")

    # ---- rebuild track 1
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name="acoustic piano", time=0))
    tr.append(mido.Message("program_change", channel=0, program=0, time=0))
    evs = []
    for on, off, p, v in keep + added:
        evs.append((on, 1, p, v))        # note_on sorts before note_off at same tick
        evs.append((off, 0, p, 0))
    evs.sort()
    now = 0
    for tick_abs, kind, p, v in evs:
        d = tick_abs - now
        now = tick_abs
        if kind == 1:
            tr.append(mido.Message("note_on", channel=0, note=p, velocity=v, time=d))
        else:
            tr.append(mido.Message("note_on", channel=0, note=p, velocity=0, time=d))

    out = mido.MidiFile(type=1, ticks_per_beat=tpb)
    out.tracks.append(mid.tracks[0])
    out.tracks.append(tr)
    out.save(dst)
    print(f"wrote {dst}  ({dst.stat().st_size} bytes, {len(keep)+len(added)} notes)")

    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    pn = lambda p: f"{names[p % 12]}{p // 12 - 1}"
    print("  " + " ".join(f"{pn(p)}" for _, p, _ in melody))


def main():
    import sys
    variant = sys.argv[1] if len(sys.argv) > 1 else "a"
    if variant == "b":
        build(SRC, DST_B, MELODY_B)
    elif variant == "5":
        build(SRC, DST_5, MELODY_V5)
    elif variant == "6":
        build(SRC, DST_6, MELODY_V6)
    else:
        build(SRC, DST, MELODY)


if __name__ == "__main__":
    main()
