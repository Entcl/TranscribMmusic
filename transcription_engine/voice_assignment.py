"""Assign polyphonic notes to independent voices with continuity costs.

Assignment considers pitch proximity and melodic direction, temporal overlap
and gap, and optional spectral-centroid timbre evidence.  It is not a simple
pitch sort: simultaneous notes cannot share a voice when enough voices are
available, and the cost function decides which previous voice continues each
note.  Voice labels remain an inference and ambiguous assignments are flagged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .errors import VoiceAssignmentError
from .models import NoteEvent


@dataclass
class _VoiceState:
    notes: list[int] = field(default_factory=list)
    last_pitch: int | None = None
    last_end: float = -math.inf
    last_timbre: float | None = None
    last_interval: float = 0.0
    mean_pitch: float = 0.0


def compute_max_polyphony(notes: Sequence[NoteEvent]) -> int:
    events: list[tuple[float, int]] = []
    for note in notes:
        events.append((float(note.start), 1))
        events.append((float(note.end), -1))
    # Ends precede starts at the same time: [a,b) and [b,c) are not simultaneous.
    events.sort(key=lambda item: (item[0], item[1]))
    active = 0
    maximum = 0
    for _time, delta in events:
        active += delta
        maximum = max(maximum, active)
    return int(maximum)


def compute_note_timbres(
    samples: np.ndarray,
    sample_rate: int,
    notes: Sequence[NoteEvent],
    *,
    n_fft: int = 2048,
    hop_length: int = 256,
) -> np.ndarray:
    """Estimate a spectral-centroid feature (Hz) for each note's attack."""
    signal = np.asarray(samples, dtype=np.float32)
    if not notes:
        return np.zeros(0, dtype=np.float32)
    try:
        import librosa

        centroid = librosa.feature.spectral_centroid(
            y=signal, sr=int(sample_rate), n_fft=int(n_fft), hop_length=int(hop_length)
        )[0]
        frame_times = librosa.frames_to_time(
            np.arange(len(centroid)), sr=int(sample_rate), hop_length=int(hop_length)
        )
    except Exception as exc:
        raise VoiceAssignmentError(
            f"无法计算声部使用的音色特征: {type(exc).__name__}: {exc}"
        ) from exc
    result = np.zeros(len(notes), dtype=np.float32)
    for index, note in enumerate(notes):
        # Attack timbre is more informative than a reverberant tail.
        end = min(note.end, note.start + 0.18)
        mask = (frame_times >= note.start - 0.01) & (frame_times <= end + 0.01)
        if not np.any(mask):
            mask = np.zeros(len(centroid), dtype=bool)
            mask[int(np.argmin(np.abs(frame_times - note.start)))] = True
        values = centroid[mask]
        result[index] = float(np.median(values)) if len(values) else 0.0
    return result


def _timbre_distance(left: float | None, right: float) -> float:
    if left is None or left <= 1.0 or right <= 1.0:
        return 0.0
    return min(2.5, abs(math.log2((right + 100.0) / (left + 100.0))))


def assign_voices(
    notes: Sequence[NoteEvent],
    *,
    voice_count: int | None = None,
    timbre: Sequence[float] | None = None,
    max_auto_voices: int = 16,
    overlap_tolerance_s: float = 0.025,
    new_voice_cost: float = 3.2,
) -> tuple[list[NoteEvent], dict[str, Any]]:
    """Return notes with voices and diagnostics about ambiguity/overlap."""
    try:
        if not notes:
            return [], {
                "voice_count": 0,
                "requested_voice_count": voice_count,
                "max_polyphony": 0,
                "overlap_violations": 0,
                "ambiguous_notes": 0,
                "method": "continuity+overlap+pitch_motion+timbre",
            }
        source = sorted(notes, key=lambda item: (item.start, -item.pitch, item.end, item.pitch))
        max_polyphony = compute_max_polyphony(source)
        if voice_count is not None:
            if not 1 <= int(voice_count) <= 16:
                raise VoiceAssignmentError("voice_count 必须在 [1, 16]")
            target = int(voice_count)
        else:
            target = max(1, min(int(max_auto_voices), max_polyphony or 1))
        if timbre is not None and len(timbre) != len(notes):
            raise VoiceAssignmentError("timbre 特征长度必须与音符数量一致")
        # Reorder timbre to match ``source`` (notes preserve their identity via
        # index); build a key->feature mapping using list identity first.
        timbre_by_id = {}
        if timbre is not None:
            timbre_by_id = {id(note): float(timbre[index]) for index, note in enumerate(notes)}
        states: list[_VoiceState] = []
        assigned_voice: dict[int, int] = {}
        confidence_by_id: dict[int, float] = {}
        overlap_count = 0
        ambiguous_count = 0
        for note in source:
            note_timbre = timbre_by_id.get(id(note))
            costs: list[float] = []
            overlaps: list[float] = []
            for state in states:
                overlap = max(0.0, state.last_end - note.start)
                if overlap > 0.0 and overlap <= overlap_tolerance_s:
                    overlap = 0.0
                overlap_penalty = 0.0 if overlap <= 0 else 120.0 + 900.0 * overlap
                expected = (
                    float(state.last_pitch) + 0.20 * state.last_interval
                    if state.last_pitch is not None
                    else float(note.pitch)
                )
                pitch_cost = min(4.5, abs(note.pitch - expected) / 12.0 * 1.6)
                register_cost = min(
                    1.2,
                    abs(note.pitch - (state.mean_pitch if state.notes else note.pitch))
                    / 24.0,
                )
                gap = max(0.0, note.start - state.last_end)
                gap_cost = min(1.0, gap * 0.10)
                timbre_cost = 2.2 * _timbre_distance(
                    state.last_timbre, note_timbre
                ) if note_timbre is not None and state.last_timbre is not None else 0.0
                motion_cost = 0.07 * abs(
                    (note.pitch - float(state.last_pitch or note.pitch))
                    - state.last_interval
                )
                used_cost = 0.15 if state.notes else 0.35
                total = (
                    overlap_penalty
                    + pitch_cost
                    + register_cost
                    + gap_cost
                    + timbre_cost
                    + motion_cost
                    + used_cost
                )
                costs.append(total)
                overlaps.append(overlap)
            chosen = -1
            can_create = len(states) < target
            best_cost = min(costs) if costs else math.inf
            if can_create and (not costs or best_cost > new_voice_cost):
                states.append(_VoiceState())
                chosen = len(states) - 1
                best_cost = new_voice_cost
                second_cost = min(costs) if costs else math.inf
            elif costs:
                chosen = int(np.argmin(costs))
                ordered_costs = sorted(costs)
                second_cost = ordered_costs[1] if len(ordered_costs) > 1 else math.inf
            else:
                states.append(_VoiceState())
                chosen = 0
                second_cost = math.inf
            if chosen < 0:
                raise VoiceAssignmentError("无法为音符选择声部")
            chosen_overlap = overlaps[chosen] if chosen < len(overlaps) else 0.0
            state = states[chosen]
            if state.last_pitch is not None:
                raw_interval = note.pitch - state.last_pitch
                state.last_interval = float(np.clip(0.6 * state.last_interval + 0.4 * raw_interval, -12, 12))
            state.notes.append(len(assigned_voice))
            state.last_pitch = note.pitch
            state.last_end = max(state.last_end, note.end)
            if note_timbre is not None:
                state.last_timbre = (
                    note_timbre
                    if state.last_timbre is None
                    else 0.7 * state.last_timbre + 0.3 * note_timbre
                )
            state.mean_pitch = (
                float(note.pitch)
                if not state.notes[:-1]
                else 0.8 * state.mean_pitch + 0.2 * float(note.pitch)
            )
            assigned_voice[id(note)] = chosen
            margin = (
                float(second_cost - best_cost)
                if math.isfinite(second_cost)
                else 4.0
            )
            confidence = float(np.clip(0.45 + 0.15 * max(0.0, margin), 0.05, 0.99))
            if margin < 0.6:
                confidence = min(confidence, 0.5)
                ambiguous_count += 1
            if chosen_overlap > 0:
                overlap_count += 1
            confidence_by_id[id(note)] = confidence
        # Renumber voices by mean register for stable, readable output.  This is
        # labelling only; assignment already happened with the cost model above.
        voice_stats = []
        for index, state in enumerate(states):
            pitches = [note.pitch for note in source if assigned_voice.get(id(note)) == index]
            voice_stats.append((float(np.mean(pitches)) if pitches else 0.0, index))
        order = [index for _mean, index in sorted(voice_stats, key=lambda item: (-item[0], item[1]))]
        remap = {old: new for new, old in enumerate(order)}
        result: list[NoteEvent] = []
        for note in source:
            old_voice = assigned_voice[id(note)]
            new_voice = remap[old_voice]
            flags = note.flags
            confidence = confidence_by_id[id(note)]
            if confidence <= 0.5 and "voice_ambiguous" not in flags:
                flags = (*flags, "voice_ambiguous")
            result.append(
                note.copy_with(
                    voice=new_voice,
                    voice_confidence=confidence,
                    flags=flags,
                )
            )
        result.sort(key=lambda item: (item.start, item.pitch, item.end))
        pitches_per_voice = {
            str(new): sum(1 for note in result if note.voice == new)
            for new in range(len(states))
        }
        diagnostics = {
            "voice_count": len(states),
            "requested_voice_count": voice_count,
            "max_polyphony": int(max_polyphony),
            "overlap_violations": int(overlap_count),
            "ambiguous_notes": int(ambiguous_count),
            "notes_per_voice": pitches_per_voice,
            "method": "continuity+overlap+pitch_motion+timbre",
            "note": (
                "混音中的声部归属是统计推断，不是音源分离真值；"
                "voice_ambiguous 标记表示最优与次优归属代价接近。"
            ),
        }
        return result, diagnostics
    except VoiceAssignmentError:
        raise
    except Exception as exc:
        raise VoiceAssignmentError(
            f"声部归属失败: {type(exc).__name__}: {exc}"
        ) from exc
