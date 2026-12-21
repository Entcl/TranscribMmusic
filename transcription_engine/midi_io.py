"""Read notes, pedal events and tempo information back from standard MIDI.

This module is read-only with respect to MIDI files.  It is used by the
cleanup A/B renderer and by the piano regression suite so that listening
renders and real-recording labels are both derived from actual standard MIDI
files rather than from in-memory shortcuts.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mido

from .models import NoteEvent


@dataclass
class MidiReadResult:
    path: str
    ticks_per_beat: int
    notes: list[NoteEvent] = field(default_factory=list)
    pedal_events: list[dict[str, Any]] = field(default_factory=list)
    tempo_events: list[dict[str, Any]] = field(default_factory=list)
    duration_s: float = 0.0
    unresolved_note_ons: int = 0
    track_count: int = 0


def _tempo_map(midi: mido.MidiFile) -> list[tuple[int, int]]:
    mapping: dict[int, int] = {0: 500_000}
    for track in midi.tracks:
        tick = 0
        for message in track:
            tick += int(message.time)
            if message.type == "set_tempo":
                mapping[int(tick)] = int(message.tempo)
            elif message.type == "end_of_track":
                break
    return sorted(mapping.items())


def _tick_to_seconds(tick: int, ticks_per_beat: int, tempos: list[tuple[int, int]]) -> float:
    seconds = 0.0
    previous_tick = 0
    tempo = 500_000
    for tempo_tick, tempo_us in tempos:
        if tempo_tick > tick:
            break
        seconds += (tempo_tick - previous_tick) * tempo / 1_000_000.0 / ticks_per_beat
        previous_tick = tempo_tick
        tempo = tempo_us
    seconds += (tick - previous_tick) * tempo / 1_000_000.0 / ticks_per_beat
    return float(seconds)


def read_midi_file(path: str | Path, *, source: str | None = None) -> MidiReadResult:
    """Decode note-on/off pairs, sustain-pedal CC64 and tempo events.

    Repeated notes of the same pitch/channel are paired in FIFO order.  Note
    timing comes from the file's own tempo map in microseconds per quarter
    note.  Unclosed note-ons at end of track are counted, not guessed.
    """

    midi_path = Path(path).expanduser().resolve()
    midi = mido.MidiFile(str(midi_path))
    ticks_per_beat = int(midi.ticks_per_beat)
    if ticks_per_beat <= 0:
        raise ValueError(f"invalid MIDI ticks_per_beat: {ticks_per_beat}")
    tempos = _tempo_map(midi)
    tempo_events = [
        {
            "tick": int(tick),
            "tempo_us": int(tempo_us),
            "bpm": round(60_000_000.0 / float(tempo_us), 6),
            "time_s": round(_tick_to_seconds(tick, ticks_per_beat, tempos), 6),
        }
        for tick, tempo_us in tempos
    ]

    notes: list[NoteEvent] = []
    pedal_events: list[dict[str, Any]] = []
    unresolved = 0
    max_tick = 0
    for track_index, track in enumerate(midi.tracks):
        tick = 0
        open_notes: dict[tuple[int, int], deque[tuple[int, int]]] = {}
        for message in track:
            tick += int(message.time)
            max_tick = max(max_tick, tick)
            if message.type == "note_on" and int(message.velocity) > 0:
                open_notes.setdefault((int(message.channel), int(message.note)), deque()).append(
                    (tick, int(message.velocity))
                )
            elif message.type == "note_off" or (
                message.type == "note_on" and int(message.velocity) == 0
            ):
                queue = open_notes.get((int(message.channel), int(message.note)))
                if not queue:
                    continue
                start_tick, velocity = queue.popleft()
                start_s = _tick_to_seconds(start_tick, ticks_per_beat, tempos)
                end_s = _tick_to_seconds(tick, ticks_per_beat, tempos)
                if end_s <= start_s:
                    continue
                notes.append(
                    NoteEvent(
                        pitch=int(message.note),
                        start=start_s,
                        end=end_s,
                        velocity=int(velocity),
                        voice=int(message.channel),
                        confidence=1.0,
                        source=source or midi_path.name,
                        flags=("midi_readback",),
                    )
                )
            elif message.type == "control_change" and int(message.control) == 64:
                pedal_events.append(
                    {
                        "time_s": round(
                            _tick_to_seconds(tick, ticks_per_beat, tempos), 6
                        ),
                        "value": int(message.value),
                        "channel": int(message.channel),
                        "track": int(track_index),
                    }
                )
        for queue in open_notes.values():
            unresolved += len(queue)
    notes.sort(key=lambda note: (note.start, note.pitch, note.end, note.voice))
    pedal_events.sort(key=lambda item: (item["time_s"], item["track"], item["value"]))
    duration_s = _tick_to_seconds(max_tick, ticks_per_beat, tempos)
    return MidiReadResult(
        path=str(midi_path),
        ticks_per_beat=ticks_per_beat,
        notes=notes,
        pedal_events=pedal_events,
        tempo_events=tempo_events,
        duration_s=float(duration_s),
        unresolved_note_ons=int(unresolved),
        track_count=len(midi.tracks),
    )


def read_midi_notes(path: str | Path, *, source: str | None = None) -> list[NoteEvent]:
    """Convenience wrapper returning only notes from :func:`read_midi_file`."""

    return read_midi_file(path, source=source).notes
