"""Standard MIDI file export using mido with one track per assigned voice."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

import mido
import numpy as np

from .errors import MidiExportError
from .models import BeatGrid, MidiExportResult, NoteEvent

TICKS_PER_BEAT = 480


def _tempo_microseconds(bpm: float) -> int:
    if not np.isfinite(bpm) or bpm <= 0:
        raise MidiExportError(f"非法 BPM: {bpm!r}")
    return int(np.clip(round(60_000_000.0 / float(bpm)), 1, 0xFFFFFF))


def _tick_mapper(
    beat_grid: BeatGrid | None,
    notes: Sequence[NoteEvent],
    ticks_per_beat: int,
) -> tuple[Any, list[tuple[int, int, float]]]:
    """Return a seconds→tick function and (tick, tempo_us, bpm) events."""
    if beat_grid is not None and len(beat_grid.beat_times) >= 2 and not beat_grid.steady:
        beat_times = np.asarray(beat_grid.beat_times, dtype=np.float64)
        dt = np.maximum(np.diff(beat_times), 1e-6)
        dt0 = float(dt[0])
        first_beat_tick = int(round(float(beat_times[0]) / dt0 * ticks_per_beat))
        beat_ticks = first_beat_tick + np.arange(len(beat_times), dtype=np.float64) * ticks_per_beat
        times = np.concatenate([[0.0], beat_times])
        ticks = np.concatenate([[0.0], beat_ticks])
        # Remove a duplicate time zero to keep np.interp well-defined.
        if abs(times[0] - times[1]) < 1e-9:
            times = times[1:]
            ticks = ticks[1:]
        first_dt = float(dt[0])
        last_dt = float(dt[-1])
        last_anchor_time = float(times[-1])
        last_anchor_tick = float(ticks[-1])

        def seconds_to_tick(seconds: float | np.ndarray) -> np.ndarray:
            values = np.asarray(seconds, dtype=np.float64)
            mapped = np.interp(values, times, ticks, left=0.0, right=float("inf"))
            before = values < 0.0
            mapped = np.where(before, 0.0, mapped)
            after = values > last_anchor_time
            if np.any(after):
                mapped = np.where(
                    after,
                    last_anchor_tick + (values - last_anchor_time) / last_dt * ticks_per_beat,
                    mapped,
                )
            # Before the first tracked beat, preserve zero at audio time zero.
            pre = (values >= 0.0) & (values < max(0.0, float(beat_times[0])))
            if np.any(pre):
                mapped = np.where(pre, values / first_dt * ticks_per_beat, mapped)
            return mapped

        events: dict[int, tuple[int, float]] = {}
        tempo0 = _tempo_microseconds(60.0 / first_dt)
        events[0] = (tempo0, 60.0 / first_dt)
        for index in range(1, len(beat_times) - 1):
            tick = int(round(beat_ticks[index]))
            bpm = 60.0 / float(dt[index])
            events[tick] = (_tempo_microseconds(bpm), bpm)
        if len(beat_times) >= 2:
            # After the final tracked beat, continue with the final interval.
            tick = int(round(beat_ticks[-1]))
            bpm = 60.0 / float(dt[-1])
            events.setdefault(tick, (_tempo_microseconds(bpm), bpm))
        return seconds_to_tick, [(tick, tup[0], tup[1]) for tick, tup in sorted(events.items())]
    bpm = float(beat_grid.bpm) if beat_grid is not None else 120.0
    if not np.isfinite(bpm) or bpm <= 0:
        bpm = 120.0
    seconds_per_tick = 60.0 / bpm / ticks_per_beat

    def constant_mapper(seconds: float | np.ndarray) -> np.ndarray:
        values = np.asarray(seconds, dtype=np.float64)
        return np.maximum(values, 0.0) / seconds_per_tick

    return constant_mapper, [(0, _tempo_microseconds(bpm), bpm)]


def _build_track(
    events: Iterable[tuple[int, int, int, mido.Message]],
    *,
    end_tick: int,
) -> mido.MidiTrack:
    track = mido.MidiTrack()
    ordered = sorted(events, key=lambda item: (item[0], item[1], item[2]))
    last_tick = 0
    for absolute_tick, _priority, _sequence, message in ordered:
        tick = max(last_tick, int(absolute_tick))
        track.append(message.copy(time=tick - last_tick))
        last_tick = tick
    if not ordered or last_tick < end_tick:
        track.append(mido.MetaMessage("end_of_track", time=end_tick - last_tick))
    return track


def export_midi(
    path: str | Path,
    notes: Sequence[NoteEvent],
    beat_grid: BeatGrid | None,
    *,
    quantized: bool = False,
    programs: dict[int, int] | None = None,
    ticks_per_beat: int = TICKS_PER_BEAT,
    marker: str | None = None,
) -> MidiExportResult:
    """Write a type-1 MIDI file with a conductor track and one track per voice.

    Ticks are derived from seconds through the beat grid.  For variable tempo,
    a tempo event is written at every tracked beat so playback follows the
    measured tempo map rather than a fixed BPM.
    """
    destination = Path(path).expanduser().resolve()
    try:
        if int(ticks_per_beat) <= 0:
            raise MidiExportError("ticks_per_beat 必须为正")
        note_list = list(notes)
        if len(note_list) > 100_000:
            raise MidiExportError("单次导出的音符数量过大（>100000），请分段处理")
        voices = sorted({int(note.voice) for note in note_list})
        if len(voices) > 16:
            raise MidiExportError("MIDI 每轨独立通道最多支持 16 个声部")
        channel_by_voice = {voice: index for index, voice in enumerate(voices)}
        programs = programs or {}
        mapper, tempo_events = _tick_mapper(beat_grid, note_list, int(ticks_per_beat))
        max_tick = 0
        # Voice tracks.
        voice_events: dict[int, list[tuple[int, int, int, mido.Message]]] = {
            voice: [] for voice in voices
        }
        note_serial = 0
        for note in note_list:
            channel = channel_by_voice[int(note.voice)]
            start_tick = int(round(float(mapper(note.start))))
            end_tick = int(round(float(mapper(note.end))))
            start_tick = max(0, start_tick)
            end_tick = max(start_tick + 1, end_tick)
            max_tick = max(max_tick, end_tick)
            on = mido.Message(
                "note_on",
                channel=channel,
                note=int(note.pitch),
                velocity=int(np.clip(note.velocity, 1, 127)),
                time=0,
            )
            off = mido.Message(
                "note_off",
                channel=channel,
                note=int(note.pitch),
                velocity=0,
                time=0,
            )
            # Priority: meta, program, note-off, note-on.  An off at the same
            # tick must precede a re-attack of the same pitch.
            voice_events[int(note.voice)].append((start_tick, 3, note_serial, on))
            voice_events[int(note.voice)].append((end_tick, 2, note_serial, off))
            note_serial += 1

        midi = mido.MidiFile(type=1, ticks_per_beat=int(ticks_per_beat))
        conductor: list[tuple[int, int, int, mido.Message]] = [
            (0, 0, 0, mido.MetaMessage("track_name", name="Tempo Map", time=0)),
        ]
        for idx, (tick, tempo_us, _bpm) in enumerate(tempo_events):
            conductor.append(
                (
                    tick,
                    0,
                    idx + 1,
                    mido.MetaMessage("set_tempo", tempo=tempo_us, time=0),
                )
            )
        if beat_grid is not None and beat_grid.beats_per_bar:
            conductor.append(
                (
                    0,
                    0,
                    len(tempo_events) + 1,
                    mido.MetaMessage(
                        "time_signature",
                        numerator=int(beat_grid.beats_per_bar),
                        denominator=4,
                        clocks_per_click=24,
                        notated_32nd_notes_per_beat=8,
                    ),
                )
            )
        conductor.append(
            (
                0,
                0,
                len(tempo_events) + 2,
                mido.MetaMessage(
                    "marker",
                    text=(
                        str(marker)
                        if marker is not None
                        else ("quantized" if quantized else "raw_unquantized")
                    ),
                    time=0,
                ),
            )
        )
        midi.tracks.append(_build_track(conductor, end_tick=max(0, max_tick)))
        for voice in voices:
            channel = channel_by_voice[voice]
            events: list[tuple[int, int, int, mido.Message]] = [
                (0, 0, 0, mido.MetaMessage("track_name", name=f"Voice {voice + 1}", time=0)),
                (
                    0,
                    1,
                    0,
                    mido.Message(
                        "program_change",
                        channel=channel,
                        program=int(np.clip(programs.get(voice, 0), 0, 127)),
                        time=0,
                    ),
                ),
            ]
            events.extend(voice_events[voice])
            midi.tracks.append(_build_track(events, end_tick=max(0, max_tick)))
        if len(midi.tracks) == 1 and not note_list:
            # Still provide an empty, valid note track so type-1 consumers have
            # a predictable structure.
            midi.tracks.append(
                _build_track(
                    [
                        (0, 0, 0, mido.MetaMessage("track_name", name="Voice 1 (empty)", time=0)),
                        (
                            0,
                            1,
                            0,
                            mido.Message("program_change", channel=0, program=0, time=0),
                        ),
                    ],
                    end_tick=0,
                )
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            midi.save(str(tmp))
            os.replace(tmp, destination)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return MidiExportResult(
            path=str(destination),
            quantized=bool(quantized),
            note_count=len(note_list),
            voice_count=len(voices),
            track_count=len(midi.tracks),
            duration_s=max((float(n.end) for n in note_list), default=0.0),
            ticks_per_beat=int(ticks_per_beat),
            tempo_events=[
                {"tick": int(tick), "tempo_us": int(us), "bpm": round(float(bpm), 6)}
                for tick, us, bpm in tempo_events
            ],
            channel_by_voice=channel_by_voice,
        )
    except MidiExportError:
        raise
    except Exception as exc:
        raise MidiExportError(f"MIDI 导出失败: {type(exc).__name__}: {exc}") from exc
