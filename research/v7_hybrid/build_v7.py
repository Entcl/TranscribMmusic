# -*- coding: utf-8 -*-
"""build_v7.py - the hybrid the user approved.

Base: v3b (its rhythm, durations, legato, long phrase-end notes, velocities).
Change: only the pitches that survived BOTH independent arbitrations.

The promised "quantise the bass" step turned out to be unnecessary: the phase
fit shows v3b's two hands are already aligned to each other (melody +220.00 ms,
bass +219.72 ms, i.e. 0.3 ms apart).  The 22 ms flam was v5's problem alone --
its melody moved to the grid and its bass did not.  So no timing is touched.

Note numbers are edited in place: every message keeps its original delta time,
so the tempo map, durations and micro-timing are preserved exactly.

NOTE ON TICKS: iterating a MidiTrack yields delta times in TICKS, whereas
iterating the MidiFile yields them in SECONDS.  This script converts explicitly
through the tempo map so it cannot make that mistake.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import json
import sys

import mido

ONE = _DATA
V3B = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
SL = _os.path.join(_HERE, "slots2.json")
FP = _os.path.join(_HERE, "final_pitch2.json")
MT = _os.path.join(_HERE, "match.json")
OUT = ONE + r'\1m34-2m03transcription_hybrid_v7.mid'
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def pn(p):
    return f'{NAMES[int(p) % 12]}{int(p) // 12 - 1}'


def tempo_map(mid):
    """Sorted (abs_tick, microseconds_per_beat) across the whole file."""
    ev = []
    for tr in mid.tracks:
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == 'set_tempo':
                ev.append((t, msg.tempo))
    ev.sort()
    if not ev or ev[0][0] != 0:
        ev.insert(0, (0, 500000))
    return ev


def tick_to_sec(ev, tick, tpb):
    sec = 0.0
    last_t = 0
    tempo = ev[0][1]
    for t, tp in ev:
        if t > tick:
            break
        sec += mido.tick2second(t - last_t, tpb, tempo)
        last_t = t
        tempo = tp
    sec += mido.tick2second(tick - last_t, tpb, tempo)
    return sec


def main():
    sl = json.load(open(SL))
    fp = {r['k']: r for r in json.load(open(FP))['rows']}
    mt = {r['k']: r for r in json.load(open(MT))['rows']}

    agree = sorted(k for k in fp
                   if k in mt and fp[k]['verdict'] == 'TAKE v5'
                   and mt[k]['verdict'] == 'TAKE v5')
    print('pitch changes supported by both independent tests:')
    for k in agree:
        print(f'  slot {k:4d}  {pn(fp[k]["p3"])} -> {pn(fp[k]["p5"])}   '
              f'(model ranks {fp[k]["rank3"]}->{fp[k]["rank5"]}, '
              f'match delta {mt[k]["delta"]:+.4f})')

    mid = mido.MidiFile(V3B)
    tpb = mid.ticks_per_beat
    ev = tempo_map(mid)

    # absolute tick + absolute seconds for every message
    rows = []
    for ti, tr in enumerate(mid.tracks):
        t = 0
        for i, msg in enumerate(tr):
            t += msg.time
            rows.append((ti, i, t, tick_to_sec(ev, t, tpb), msg))

    n_before = sum(1 for r in rows if r[4].type == 'note_on' and r[4].velocity > 0)
    end_sec = max(r[3] for r in rows)
    print(f'\nv3b: {n_before} notes, ends at {end_sec:.4f} s, tpb {tpb}')

    changed = 0
    for k in agree:
        z = next((x for x in sl['v3b_mel'] if x['k'] == k), None)
        if z is None:
            print(f'  !! slot {k} not in the v3b melody list')
            continue
        want, old, tgt = fp[k]['p5'], z['pitch'], z['t']
        hit = next(((ti, i, t, s) for ti, i, t, s, m in rows
                    if m.type == 'note_on' and m.velocity > 0 and m.note == old
                    and abs(s - tgt) < 0.002), None)
        if hit is None:
            cand = [(s, m.note) for ti, i, t, s, m in rows
                    if m.type == 'note_on' and m.velocity > 0
                    and abs(s - tgt) < 0.030]
            print(f'  !! slot {k}: no note_on {pn(old)} at {tgt:.4f}s; '
                  f'nearby {[(round(s, 4), n) for s, n in cand]}')
            continue
        ti, i, t, s = hit
        mid.tracks[ti][i].note = want
        off_t = s + z['dur']
        done = False
        for tj, j, t2, s2, m2 in rows:
            is_off = (m2.type == 'note_off'
                      or (m2.type == 'note_on' and m2.velocity == 0))
            if tj == ti and j > i and is_off and m2.note == old \
                    and abs(s2 - off_t) < 0.002:
                mid.tracks[tj][j].note = want
                done = True
                break
        print(f'  slot {k:4d}: {pn(old)} -> {pn(want)} at {s:.4f}s '
              f'({"off matched" if done else "OFF NOT MATCHED"})')
        changed += 1

    mid.save(OUT)

    chk = mido.MidiFile(OUT)
    ev2 = tempo_map(chk)
    rows2 = []
    for ti, tr in enumerate(chk.tracks):
        t = 0
        for i, msg in enumerate(tr):
            t += msg.time
            rows2.append((ti, i, t, tick_to_sec(ev2, t, chk.ticks_per_beat), msg))
    n_after = sum(1 for r in rows2 if r[4].type == 'note_on' and r[4].velocity > 0)
    end2 = max(r[3] for r in rows2)
    same_time = sum(1 for a, b in zip(rows, rows2) if a[2] == b[2])

    print(f'\nwrote {OUT}')
    print(f'  notes {n_before} -> {n_after}   end {end_sec:.4f} -> {end2:.4f} s   '
          f'tpb {chk.ticks_per_beat}   tracks {len(chk.tracks)}')
    print(f'  messages with identical tick position: {same_time}/{len(rows)}')
    print(f'  pitch changes applied: {changed}')

    # verify the change actually landed
    for k in agree:
        z = next(x for x in sl['v3b_mel'] if x['k'] == k)
        got = [(round(s, 4), m.note) for ti, i, t, s, m in rows2
               if m.type == 'note_on' and m.velocity > 0 and abs(s - z['t']) < 0.002]
        print(f'  slot {k} now reads {got}  (wanted {pn(fp[k]["p5"])} '
              f'= {fp[k]["p5"]})')


if __name__ == '__main__':
    main()
