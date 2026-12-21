"""Read notes, pedal events and tempo information back from standard MIDI.

This module is read-only with respect to MIDI files.  It is used by the
cleanup A/B renderer and by the piano regression suite so that listening
renders and real-recording labels are both derived from actual standard MIDI
files rather than from in-memory shortcuts.
"""

from __future__ import annotations

import math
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


def _finite_seconds(value: Any) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) else None


def read_midi_file(path: str | Path, *, source: str | None = None) -> MidiReadResult:
    """Decode note-on/off pairs, sustain-pedal CC64 and tempo events.

    Repeated notes of the same pitch/channel are paired in FIFO order.  Note
    timing comes from the file's own tempo map in microseconds per quarter
    note.  Unclosed note-ons at end of track are counted, not guessed.
    """

    midi_path = Path(path).expanduser().resolve()
    midi = mido.MidiFile(str(midi_path))
    if int(midi.type) == 2:
        raise ValueError(
            "MIDI type 2 contains independent sequences and cannot be mapped "
            "onto one shared timeline"
        )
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
        pedal_start = len(pedal_events)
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
        track_end_s = _tick_to_seconds(tick, ticks_per_beat, tempos)
        for event in pedal_events[pedal_start:]:
            event["track_end_s"] = round(float(track_end_s), 6)
        for queue in open_notes.values():
            unresolved += len(queue)
    notes.sort(key=lambda note: (note.start, note.pitch, note.end, note.voice))
    # Stable time/track ordering keeps same-tick down/up order within a track.
    pedal_events.sort(key=lambda item: (item["time_s"], item["track"]))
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


def apply_sustain_pedal(
    notes: list[NoteEvent],
    pedal_events: list[dict[str, Any]],
    end_time_s: float | None = None,
) -> list[NoteEvent]:
    """Return notes extended to CC64 pedal-up on their own MIDI channel.

    CC64 values >= 64 mean pedal down.  Notes that have already been released
    while their channel's pedal is down keep sounding until the matching
    pedal-up event.  Notes on other channels are untouched.  An unclosed
    pedal-down interval ends at ``end_time_s`` (callers reading a MIDI file
    should pass ``MidiReadResult.duration_s``), otherwise at the event's
    per-track end time from :func:`read_midi_file`.

    When neither a valid file end nor a per-track end is available, the
    fallback is the latest timestamp known on that same channel from its notes
    and pedal events.  This conservative horizon never invents sustain beyond
    the available evidence, so the result can remain unchanged.
    """

    by_channel: dict[int, list[dict[str, Any]]] = {}
    latest_by_channel: dict[int, float] = {}
    for event in pedal_events:
        channel = int(event.get("channel", 0))
        by_channel.setdefault(channel, []).append(event)
        time_s = _finite_seconds(event.get("time_s"))
        if time_s is not None:
            latest_by_channel[channel] = max(
                latest_by_channel.get(channel, 0.0), time_s
            )
    for note in notes:
        channel = int(note.voice)
        for value in (note.start, note.end):
            seconds = _finite_seconds(value)
            if seconds is not None:
                latest_by_channel[channel] = max(
                    latest_by_channel.get(channel, 0.0), seconds
                )
    explicit_end = _finite_seconds(end_time_s)
    intervals_by_channel: dict[int, list[tuple[float, float]]] = {}
    for channel, events in by_channel.items():
        intervals: list[tuple[float, float]] = []
        down_at: float | None = None
        down_event: dict[str, Any] | None = None
        # ``time_s`` is already in seconds; track-order sorting preserves the
        # stable within-track order of same-time down/up events.
        for event in sorted(
            events,
            key=lambda item: (
                float(item["time_s"]),
                int(item.get("track", 0)),
            ),
        ):
            value = int(event["value"])
            time_s = float(event["time_s"])
            if value >= 64 and down_at is None:
                down_at = time_s
                down_event = event
            elif value < 64 and down_at is not None:
                if time_s > down_at:
                    intervals.append((down_at, time_s))
                down_at = None
                down_event = None
        if down_at is not None and down_event is not None:
            track_end = _finite_seconds(down_event.get("track_end_s"))
            if explicit_end is not None and explicit_end >= down_at:
                open_end = explicit_end
            elif track_end is not None and track_end >= down_at:
                open_end = track_end
            else:
                # No reliable file/track bound: use the latest timestamp
                # available on this channel rather than guessing extra time.
                open_end = latest_by_channel.get(channel, down_at)
            if open_end > down_at:
                intervals.append((down_at, open_end))
        intervals_by_channel[channel] = intervals

    extended: list[NoteEvent] = []
    for note in notes:
        end = float(note.end)
        for down_at, up_at in intervals_by_channel.get(int(note.voice), ()):
            if down_at <= end < up_at:
                end = up_at
                break
        extended.append(note if end == note.end else note.copy_with(end=end))
    return extended


def read_midi_notes(path: str | Path, *, source: str | None = None) -> list[NoteEvent]:
    """Convenience wrapper returning only notes from :func:`read_midi_file`."""

    return read_midi_file(path, source=source).notes
