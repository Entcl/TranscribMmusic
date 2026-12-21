# -*- coding: utf-8 -*-
"""
rhythm_v3_final.py
==================

Repairs the late phrase of 1m34-2m03transcription_rhythm_v2.mid.

Run from anywhere:
    python rhythm_v3_final.py            # write the MIDI and the CSV report
    python rhythm_v3_final.py --dry-run  # report only, write nothing

Requires only `mido` (no numpy, no audio access): the correction itself is a
plain MIDI edit.  The audio analysis that produced the numbers is reproduced
separately by `analyze_region.py`.

Outputs
    1/1m34-2m03transcription_rhythm_v3b.mid          the new MIDI
    1/1m34-2m03transcription_rhythm_v3b_report.csv   per-note change report

Inputs are never modified.
"""
from __future__ import annotations

# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import argparse
import csv
from pathlib import Path

import mido

ROOT = Path(_PROJ)
SRC = Path(_DATA) / "1m34-2m03transcription_rhythm_v2.mid"
DST = Path(_DATA) / "1m34-2m03transcription_rhythm_v3b.mid"
REPORT = Path(_DATA) / "1m34-2m03transcription_rhythm_v3b_report.csv"

# ---------------------------------------------------------------------------
# The one change: notes starting inside this window are moved later by
# SHIFT_S seconds.  See the header of analyze_region.py for how it was measured.
T0, T1 = 15.60, 20.00
SHIFT_S = 0.0325
MAX_TICKS = 20          # safety clamp; the measured values are 11-13
# ---------------------------------------------------------------------------

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(pitch: int) -> str:
    return NOTE_NAMES[pitch % 12] + str(pitch // 12 - 1)


def read_tempo_map(mid: mido.MidiFile):
    """Absolute-tick tempo map from the conductor track."""
    ticks, us = [0], [500000]
    tick = 0
    for msg in mid.tracks[0]:
        tick += msg.time
        if msg.type == "set_tempo":
            if ticks[-1] == tick:
                us[-1] = msg.tempo
            else:
                ticks.append(tick)
                us.append(msg.tempo)
    return mid.ticks_per_beat, ticks, us


def sec_per_tick_at(tick, ticks, us, tpb):
    i = 0
    for k, t in enumerate(ticks):
        if t <= tick:
            i = k
        else:
            break
    return us[i] / 1e6 / tpb


def tick_to_sec(tick, ticks, us, tpb):
    sec = 0.0
    for k in range(len(ticks)):
        start = ticks[k]
        if tick <= start:
            break
        end = ticks[k + 1] if k + 1 < len(ticks) else tick
        span = min(tick, end) - start
        if span > 0:
            sec += span * us[k] / 1e6 / tpb
    return sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not SRC.exists():
        raise SystemExit(f"source MIDI not found: {SRC}")

    mid = mido.MidiFile(str(SRC))
    tpb, tempo_ticks, tempo_us = read_tempo_map(mid)
    inst = mid.tracks[1]

    # ---- flatten the instrument track to absolute ticks
    events, tick = [], 0
    for order, msg in enumerate(inst):
        tick += msg.time
        events.append((tick, order, msg))

    # ---- pair each note-on with its note-off (v2 writes note-off as note_on
    #      with velocity 0, which is equivalent and is preserved as-is)
    pending, pairs = {}, []
    for (tk, od, msg) in events:
        if msg.type == "note_on" and msg.velocity > 0:
            pending.setdefault((msg.channel, msg.note), []).append(
                (tk, od, msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            if pending.get(key):
                on_tk, on_od, vel = pending[key].pop(0)
                pairs.append((on_tk, on_od, tk, od, msg.channel, msg.note, vel))

    # ---- decide which notes move
    moves = {}
    rows = []
    for (on_tk, on_od, off_tk, off_od, ch, pitch, vel) in pairs:
        t = tick_to_sec(on_tk, tempo_ticks, tempo_us, tpb)
        if not (T0 <= t < T1):
            continue
        spt = sec_per_tick_at(on_tk, tempo_ticks, tempo_us, tpb)
        d = int(round(SHIFT_S / spt))
        d = max(-MAX_TICKS, min(MAX_TICKS, d))
        if d == 0:
            continue
        moves[(on_tk, ch, pitch)] = d
        rows.append((t, pitch, on_tk, d, d * spt * 1000))

    print(f"source : {SRC.name}")
    print(f"region : {T0:.2f}-{T1:.2f} s, shift {SHIFT_S*1000:+.1f} ms")
    print(f"notes  : {len(pairs)} total, {len(rows)} retimed")
    if rows:
        ds = [r[3] for r in rows]
        print(f"ticks  : {min(ds)}..{max(ds)} (median {sorted(ds)[len(ds)//2]})")

    if args.dry_run:
        for (t, pitch, tk, d, dms) in sorted(rows):
            print(f"  {t:8.4f}s  {note_name(pitch):>4}  tick {tk} -> {tk+d} "
                  f"({d:+d} = {dms:+.1f} ms)")
        return

    # ---- rebuild the track; only the note pairs move
    out_events = []
    consumed = set()
    for (on_tk, on_od, off_tk, off_od, ch, pitch, vel) in pairs:
        d = moves.get((on_tk, ch, pitch), 0)
        consumed.add((on_tk, on_od))
        consumed.add((off_tk, off_od))
        out_events.append((on_tk + d, on_od, "on", (ch, pitch, vel)))
        out_events.append((off_tk + d, off_od, "off", (ch, pitch)))

    # tempo, time signature, program change, markers, end_of_track: untouched
    for (tk, od, msg) in events:
        if (tk, od) in consumed:
            continue
        out_events.append((tk, od, "raw", msg))
    out_events.sort(key=lambda e: (e[0], e[1]))

    out = mido.MidiFile(ticks_per_beat=tpb, type=mid.type)
    out.tracks.append(mid.tracks[0].copy())
    tr = mido.MidiTrack()
    prev = 0
    for (tk, od, kind, payload) in out_events:
        delta, prev = tk - prev, tk
        if kind == "on":
            ch, pitch, vel = payload
            tr.append(mido.Message("note_on", channel=ch, note=pitch,
                                   velocity=vel, time=delta))
        elif kind == "off":
            ch, pitch = payload
            tr.append(mido.Message("note_on", channel=ch, note=pitch,
                                   velocity=0, time=delta))
        else:
            m = payload.copy()
            m.time = delta
            tr.append(m)
    out.tracks.append(tr)
    out.save(str(DST))
    print(f"wrote  : {DST}")

    with open(REPORT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["index", "note", "pitch", "time_v2_s", "tick_v2", "tick_v3",
                    "delta_ticks", "delta_ms", "reason"])
        for k, (t, pitch, tk, d, dms) in enumerate(sorted(rows)):
            w.writerow([k, note_name(pitch), pitch, f"{t:.4f}", tk, tk + d,
                        f"{d:+d}", f"{dms:+.1f}",
                        "onset 32.5 ms early vs source audio"])
    print(f"wrote  : {REPORT}")


if __name__ == "__main__":
    main()
