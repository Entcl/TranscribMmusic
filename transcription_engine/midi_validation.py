"""Read back and validate exported MIDI event integrity."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import mido
import numpy as np

from .errors import MidiValidationError
from .models import MidiValidationReport, NoteEvent


@dataclass
class _TempoSegment:
    tick: int
    seconds: float
    tempo_us: int


def _collect_tempo_map(midi: mido.MidiFile) -> list[_TempoSegment]:
    events: list[tuple[int, int]] = []
    for track in midi.tracks:
        tick = 0
        for message in track:
            tick += int(message.time)
            if message.type == "set_tempo":
                events.append((tick, int(message.tempo)))
    if not events:
        events = [(0, 500_000)]
    events.sort()
    dedup: list[tuple[int, int]] = []
    for tick, tempo in events:
        if dedup and dedup[-1][0] == tick:
            dedup[-1] = (tick, tempo)
        else:
            dedup.append((tick, tempo))
    if not dedup or dedup[0][0] > 0:
        dedup.insert(0, (0, 500_000))
    segments: list[_TempoSegment] = []
    seconds = 0.0
    last_tick = 0
    last_tempo = int(dedup[0][1])
    for tick, tempo in dedup:
        seconds += (tick - last_tick) * last_tempo / 1_000_000.0 / midi.ticks_per_beat
        segments.append(_TempoSegment(tick=int(tick), seconds=float(seconds), tempo_us=int(tempo)))
        last_tick = tick
        last_tempo = tempo
    return segments


def _tick_to_seconds(segments: Sequence[_TempoSegment], tick: int, ticks_per_beat: int) -> float:
    selected = segments[0]
    for segment in segments:
        if segment.tick <= tick:
            selected = segment
        else:
            break
    return selected.seconds + (tick - selected.tick) * selected.tempo_us / 1_000_000.0 / ticks_per_beat


def read_midi_notes(path: str | Path) -> tuple[mido.MidiFile, list[dict[str, Any]], list[_TempoSegment]]:
    """Extract note intervals, channel and track index from a MIDI file."""
    midi = mido.MidiFile(str(path))
    segments = _collect_tempo_map(midi)
    parsed: list[dict[str, Any]] = []
    for track_index, track in enumerate(midi.tracks):
        tick = 0
        active: dict[tuple[int, int], dict[str, Any]] = {}
        for message in track:
            tick += int(message.time)
            if message.type not in {"note_on", "note_off"}:
                continue
            channel = int(message.channel)
            pitch = int(message.note)
            key = (channel, pitch)
            if message.type == "note_on" and int(message.velocity) > 0:
                if key in active:
                    raise MidiValidationError(
                        f"轨道 {track_index} 通道 {channel} 音高 {pitch} 在 tick {tick} "
                        "出现未结束的重复 note_on"
                    )
                active[key] = {
                    "start_tick": int(tick),
                    "velocity": int(message.velocity),
                    "track": track_index,
                }
            else:
                if key not in active:
                    raise MidiValidationError(
                        f"轨道 {track_index} 通道 {channel} 音高 {pitch} 在 tick {tick} "
                        "出现没有对应 note_on 的 note_off"
                    )
                started = active.pop(key)
                parsed.append(
                    {
                        "pitch": pitch,
                        "channel": channel,
                        "track": track_index,
                        "velocity": started["velocity"],
                        "start_tick": started["start_tick"],
                        "end_tick": int(tick),
                        "start": _tick_to_seconds(segments, started["start_tick"], midi.ticks_per_beat),
                        "end": _tick_to_seconds(segments, tick, midi.ticks_per_beat),
                    }
                )
        if active:
            remaining = ", ".join(f"ch{c} p{p}" for c, p in sorted(active))
            raise MidiValidationError(f"轨道 {track_index} 仍有未关闭音符: {remaining}")
    parsed.sort(key=lambda item: (item["start"], item["pitch"], item["channel"], item["end"]))
    return midi, parsed, segments


def validate_midi(
    path: str | Path,
    expected_notes: Sequence[NoteEvent] | None = None,
    *,
    expected_channel_by_voice: dict[int, int] | None = None,
    time_tolerance_s: float = 0.012,
) -> MidiValidationReport:
    """Validate a file structurally and optionally compare its round-trip notes."""
    target = str(Path(path).expanduser().resolve())
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {}
    note_count = 0
    track_count = 0
    duration_s = 0.0
    try:
        midi, parsed, segments = read_midi_notes(target)
        track_count = len(midi.tracks)
        note_count = len(parsed)
        duration_s = max((item["end"] for item in parsed), default=0.0)
        if note_count == 0:
            warnings.append("MIDI 没有音符")
        if len(segments) == 0:
            errors.append("MIDI 没有可用 tempo map")
        if not parsed and expected_notes:
            errors.append("MIDI 中没有音符，但导出时预期有音符")
        durations = [item["end"] - item["start"] for item in parsed]
        stats = {
            "notes": note_count,
            "tracks": track_count,
            "ticks_per_beat": int(midi.ticks_per_beat),
            "tempo_events": len(segments),
            "pitch_min": min((item["pitch"] for item in parsed), default=None),
            "pitch_max": max((item["pitch"] for item in parsed), default=None),
            "duration_min_s": min(durations, default=None),
            "duration_max_s": max(durations, default=None),
            "channels": sorted({int(item["channel"]) for item in parsed}),
            "tracks_with_notes": sorted({int(item["track"]) for item in parsed}),
        }
        if any(item["end_tick"] <= item["start_tick"] for item in parsed):
            errors.append("发现非正时值的 MIDI 音符")
        if any(item["start_tick"] < 0 or item["end_tick"] < 0 for item in parsed):
            errors.append("发现负 tick")
        stats["notes_per_channel"] = {
            str(channel): sum(1 for item in parsed if item["channel"] == channel)
            for channel in sorted({int(item["channel"]) for item in parsed})
        }
        if expected_notes is not None:
            channel_map = expected_channel_by_voice or {}
            unmatched = list(range(len(expected_notes)))
            problems: list[str] = []
            for actual in parsed:
                expected_voice = None
                if channel_map:
                    for voice, channel in channel_map.items():
                        if channel == actual["channel"]:
                            expected_voice = int(voice)
                            break
                found: int | None = None
                for index in unmatched:
                    expected = expected_notes[index]
                    if expected.pitch != actual["pitch"]:
                        continue
                    if expected_voice is not None and expected.voice != expected_voice:
                        continue
                    if abs(expected.start - actual["start"]) > time_tolerance_s:
                        continue
                    if abs(expected.end - actual["end"]) > time_tolerance_s:
                        continue
                    if expected.velocity != actual["velocity"]:
                        continue
                    found = index
                    break
                if found is None:
                    problems.append(
                        f"多余/不匹配 MIDI 音符 p{actual['pitch']} ch{actual['channel']} "
                        f"{actual['start']:.4f}-{actual['end']:.4f} v{actual['velocity']}"
                    )
                else:
                    unmatched.remove(found)
            if unmatched:
                examples = ", ".join(
                    f"p{expected_notes[i].pitch}@{expected_notes[i].start:.3f}s"
                    for i in unmatched[:5]
                )
                problems.append(f"{len(unmatched)} 个预期音符未在 MIDI 回读中出现: {examples}")
            if problems:
                errors.extend(problems[:12])
            stats["expected_note_match_count"] = len(expected_notes) - len(unmatched)
            stats["expected_note_count"] = len(expected_notes)
            stats["time_tolerance_s"] = float(time_tolerance_s)
        if len(parsed) != note_count:
            errors.append("回读音符计数不一致")
    except MidiValidationError as exc:
        errors.append(str(exc))
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    return MidiValidationReport(
        path=target,
        valid=not errors,
        errors=errors,
        warnings=warnings,
        note_count=note_count,
        track_count=track_count,
        duration_s=float(duration_s),
        stats=stats,
    )
