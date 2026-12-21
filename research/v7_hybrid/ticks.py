# -*- coding: utf-8 -*-
"""ticks.py - the raw tick grid of both MIDIs.

NOTE ON UNITS: iterating a MidiFile (`for msg in mid`) converts delta ticks to
SECONDS using the tempo map.  Iterating a MidiTrack (`for msg in track`) yields
delta times in TICKS.  This script wants ticks, so it walks the tracks.

For each file it reports the tick grid of the melody onsets, the gaps between
them, and the tempo map -- plus a ticks -> seconds conversion so the tick
numbers can be checked against the rendered duration.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import mido

ONE = _DATA


def tempo_map(mid):
    """Sorted (abs_tick, tempo_us_per_beat) across every track."""
    ev = []
    for tr in mid.tracks:
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == 'set_tempo':
                ev.append((int(t), int(msg.tempo)))
    ev.sort()
    if not ev or ev[0][0] != 0:
        ev.insert(0, (0, 500000))
    return ev


def tick_to_sec(ev, tick, tpb):
    """Seconds from tick 0 to `tick`, walking the tempo map."""
    sec = 0.0
    last = 0
    tempo = ev[0][1]
    for t, tp in ev:
        if t > tick:
            break
        sec += mido.tick2second(t - last, tpb, tempo)
        last = t
        tempo = tp
    return sec + mido.tick2second(tick - last, tpb, tempo)


def dump(name):
    mid = mido.MidiFile(ONE + '\\' + name)
    tpb = mid.ticks_per_beat
    ev = tempo_map(mid)

    # absolute ticks for every note, per track
    notes = []
    end_tick = 0
    for ti, tr in enumerate(mid.tracks):
        t = 0
        open_notes = {}
        for msg in tr:
            t += msg.time
            if msg.type == 'note_on' and msg.velocity > 0:
                open_notes.setdefault((msg.channel, msg.note), []).append(int(t))
            elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
                k = (msg.channel, msg.note)
                if open_notes.get(k):
                    on = open_notes[k].pop(0)
                    notes.append((on, int(t), msg.note))
        end_tick = max(end_tick, int(t))
    notes.sort()

    print(name)
    print(f'  ticks_per_beat {tpb}   tracks {len(mid.tracks)}   notes {len(notes)}')
    print(f'  last event tick {end_tick}   '
          f'= {tick_to_sec(ev, end_tick, tpb):.4f} s')

    ons = sorted({n[0] for n in notes})
    print(f'  distinct onset ticks {len(ons)}')
    print(f'  first 12 ticks {ons[:12]}')

    from collections import Counter
    d = [b - a for a, b in zip(ons, ons[1:])]
    print(f'  onset-tick gaps: {Counter(d).most_common(10)}')

    # ticks -> ms, per tempo segment (the useful number when editing)
    print('  tempo map:')
    for i, (t, tp) in enumerate(ev):
        ms_per_tick = mido.tick2second(1, tpb, tp) * 1000
        print(f'     tick {t:6d}  tempo {tp:7d}  bpm {60e6 / tp:7.3f}  '
              f'{ms_per_tick:.4f} ms/tick')
    return notes


def main():
    a = dump('1m34-2m03transcription_rhythm_v3b.mid')
    print()
    b = dump('1m34-2m03transcription_rhythm_v5.mid')

    print()
    print('cross-check: identical tick grids?')
    sa = {(x[0], x[2]) for x in a}
    sb = {(x[0], x[2]) for x in b}
    print(f'  v3b {len(a)} notes, v5 {len(b)} notes')
    print(f'  identical (onset tick, pitch) pairs: {len(sa & sb)}')


if __name__ == '__main__':
    main()
