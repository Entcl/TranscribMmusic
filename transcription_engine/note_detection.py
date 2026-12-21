"""Decode frame-level polyphonic activations into note events.

The decoder intentionally works on any [frames, 88] piano-roll pair.  It allows
multiple simultaneous pitches, keeps repeated notes at the same pitch separate
and does not apply any rhythmic grid.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import find_peaks

from .config import TranscriptionConfig
from .errors import NoteDetectionError
from .models import MIDI_HIGH, MIDI_LOW, MIDI_PITCH_COUNT, NoteEvent


_SHORT_LOCAL_RESCUE_FRAME_RATIO = 0.75
_SHORT_LOCAL_RESCUE_MAX_DURATION_S = 0.15
_SHORT_LOCAL_RESCUE_CONFIDENCE_MARGIN = 0.10


def _threshold_velocity(confidence: float) -> int:
    return int(np.clip(round(30.0 + 92.0 * float(confidence)), 1, 127))


def _frame_rate(times: np.ndarray) -> float:
    if len(times) < 2:
        return 0.0
    delta = np.diff(times)
    delta = delta[delta > 0]
    if not len(delta):
        return 0.0
    return float(1.0 / np.median(delta))


def _segment_end(
    frames: np.ndarray,
    start: int,
    threshold: float,
    max_gap: int,
) -> int:
    """Return exclusive end frame, tolerating a short dip in activation."""
    end = start
    gap = 0
    index = start
    length = len(frames)
    while index < length:
        if frames[index] >= threshold:
            end = index + 1
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break
        index += 1
    return int(end)


def decode_note_events(
    note_activations: np.ndarray,
    onset_activations: np.ndarray,
    times: np.ndarray,
    *,
    frame_threshold: float = 0.5,
    onset_threshold: float | None = None,
    min_note_duration_s: float = 0.05,
    source: str = "activation",
    allow_frame_only_notes: bool = True,
    low_midi: int = MIDI_LOW,
    high_midi: int = MIDI_HIGH,
    max_gap_frames: int = 2,
) -> list[NoteEvent]:
    """Convert multiple-pitch probabilities to polyphonic note events."""

    try:
        frames = np.asarray(note_activations, dtype=np.float32)
        onsets = np.asarray(onset_activations, dtype=np.float32)
        times = np.asarray(times, dtype=np.float64)
        if frames.ndim != 2 or frames.shape[1] != MIDI_PITCH_COUNT:
            raise NoteDetectionError(
                f"note_activations 形状应为 [T, {MIDI_PITCH_COUNT}]，实际 {frames.shape}"
            )
        if onsets.shape != frames.shape:
            raise NoteDetectionError(
                f"onset_activations 形状 {onsets.shape} 与 note_activations {frames.shape} 不一致"
            )
        if len(times) != len(frames):
            raise NoteDetectionError(
                f"时间轴长度 {len(times)} 与激活帧数 {len(frames)} 不一致"
            )
        if len(times) < 2:
            return []
        if np.any(np.diff(times) <= 0):
            raise NoteDetectionError("时间轴必须严格递增")
        if not np.isfinite(frames).all() or not np.isfinite(onsets).all():
            raise NoteDetectionError("pitch activation 含 NaN/Inf")
        threshold = float(np.clip(frame_threshold, 0.0, 1.0))
        onset_thr = threshold if onset_threshold is None else float(onset_threshold)
        fps = _frame_rate(times)
        min_frames = max(1, int(np.ceil(float(min_note_duration_s) * fps - 1e-9)))
        low = max(0, int(low_midi) - MIDI_LOW)
        high = min(MIDI_PITCH_COUNT - 1, int(high_midi) - MIDI_LOW)
        if low > high:
            raise NoteDetectionError("音高范围为空")
        notes: list[NoteEvent] = []

        for column in range(low, high + 1):
            midi = column + MIDI_LOW
            frame_col = frames[:, column]
            onset_col = onsets[:, column]
            # find_peaks misses a high first frame; add an edge onset explicitly.
            peak_indices, _ = find_peaks(
                onset_col, height=onset_thr, distance=2, plateau_size=1
            )
            peaks = [int(item) for item in peak_indices]
            if onset_col[0] >= onset_thr and (
                not peaks or peaks[0] > 1
            ):
                peaks.insert(0, 0)
            peaks = sorted(set(peaks))

            used = np.zeros(len(frame_col), dtype=bool)
            for peak_index, peak in enumerate(peaks):
                if peak >= len(frame_col) - 1:
                    # Onsets at the very last frame do not form a valid note.
                    continue
                # Onset and frame outputs can be 1-3 frames apart.  Use the first
                # active frame as note start when the activation is delayed.
                local = frame_col[peak : min(len(frame_col), peak + 4)]
                active_local = np.flatnonzero(local >= threshold)
                local_rescue = False
                if len(active_local):
                    start = peak + int(active_local[0])
                else:
                    rescue_threshold = (
                        threshold * _SHORT_LOCAL_RESCUE_FRAME_RATIO
                    )
                    if (
                        float(np.max(local)) < rescue_threshold
                        or float(onset_col[peak]) < threshold
                    ):
                        continue
                    rescue_active = np.flatnonzero(local >= rescue_threshold)
                    if not len(rescue_active):
                        continue
                    start = peak + int(rescue_active[0])
                    local_rescue = True
                if start >= len(frame_col) - 1:
                    continue
                next_peak = peaks[peak_index + 1] if peak_index + 1 < len(peaks) else len(frame_col)
                end = _segment_end(
                    frame_col,
                    start,
                    threshold * _SHORT_LOCAL_RESCUE_FRAME_RATIO
                    if local_rescue
                    else threshold,
                    max_gap_frames,
                )
                end = min(end, next_peak)
                if end - start < min_frames:
                    continue
                if local_rescue:
                    max_rescue_frames = max(
                        min_frames,
                        int(
                            np.ceil(
                                _SHORT_LOCAL_RESCUE_MAX_DURATION_S * fps
                            )
                        ),
                    )
                    if end - start > max_rescue_frames or used[start]:
                        continue
                frame_region = frame_col[start:end]
                confidence = 0.55 * float(np.mean(frame_region)) + 0.45 * float(
                    np.clip(onset_col[peak], 0.0, 1.0)
                )
                if (
                    local_rescue
                    and confidence
                    < threshold + _SHORT_LOCAL_RESCUE_CONFIDENCE_MARGIN
                ):
                    continue
                note = NoteEvent(
                    pitch=midi,
                    start=float(times[start]),
                    end=float(times[end - 1] + _frame_step(times)),
                    velocity=_threshold_velocity(confidence),
                    confidence=float(np.clip(confidence, 0.0, 1.0)),
                    source=source,
                    onset_strength=float(np.clip(onset_col[peak], 0.0, 1.0)),
                    flags=("short_local_evidence",) if local_rescue else (),
                )
                notes.append(note)
                used[max(0, start - 1) : min(len(used), end + 1)] = True

            if not allow_frame_only_notes:
                continue
            # Only frame regions that actually meet the user's confidence
            # threshold may become frame-only notes.  A lower 0.92× threshold
            # used to turn every release/tail dip into a separate short note.
            region = (frame_col >= threshold) & (~used)
            indices = np.flatnonzero(region)
            if not len(indices):
                continue
            splits = np.flatnonzero(np.diff(indices) > 1) + 1
            for group in np.split(indices, splits):
                if not len(group):
                    continue
                start = int(group[0])
                end = int(group[-1]) + 1
                if end - start < min_frames:
                    continue
                mean_activation = float(np.mean(frame_col[start:end]))
                onset_peak = float(np.max(onset_col[max(0, start - 1) : min(len(onset_col), start + 2)]))
                confidence = 0.62 * mean_activation + 0.38 * onset_peak
                if confidence < threshold:
                    continue
                notes.append(
                    NoteEvent(
                        pitch=midi,
                        start=float(times[start]),
                        end=float(times[end - 1] + _frame_step(times)),
                        velocity=_threshold_velocity(confidence),
                        confidence=float(np.clip(confidence, 0.0, 1.0)),
                        source=source,
                        onset_strength=onset_peak,
                        flags=("frame_only",),
                    )
                )
        notes.sort(key=lambda item: (item.start, item.pitch, item.end))
        return _resolve_same_pitch_overlaps(notes)
    except NoteDetectionError:
        raise
    except Exception as exc:
        raise NoteDetectionError(f"音符解码失败: {type(exc).__name__}: {exc}") from exc


def _frame_step(times: np.ndarray) -> float:
    delta = np.diff(times)
    delta = delta[delta > 0]
    if not len(delta):
        return 0.0
    return float(np.median(delta))


def _resolve_same_pitch_overlaps(notes: list[NoteEvent]) -> list[NoteEvent]:
    """Make same-pitch events non-overlapping without deleting repeated notes."""
    ordered = sorted(notes, key=lambda item: (item.pitch, item.start, -item.end))
    by_pitch: dict[int, list[NoteEvent]] = {}
    for note in ordered:
        by_pitch.setdefault(note.pitch, []).append(note)
    result: list[NoteEvent] = []
    for pitch_notes in by_pitch.values():
        cleaned: list[NoteEvent] = []
        for note in pitch_notes:
            if cleaned and note.start < cleaned[-1].end - 1e-9:
                previous = cleaned[-1]
                # A new onset starts before the previous note ends.  If the two
                # onsets are nearly identical, keep the stronger event; otherwise
                # trim the old note at the new attack (legato re-articulation).
                if abs(note.start - previous.start) <= 0.025:
                    replacement = (
                        note
                        if (note.confidence, note.duration) > (previous.confidence, previous.duration)
                        else previous
                    )
                    cleaned[-1] = replacement
                    continue
                if note.start > previous.start + 1e-4:
                    cleaned[-1] = previous.copy_with(end=note.start)
            cleaned.append(note)
        result.extend(cleaned)
    result.sort(key=lambda item: (item.start, item.pitch, item.end))
    return result


def decode_from_analysis(analysis, config: TranscriptionConfig, *, source: str | None = None):
    return decode_note_events(
        analysis.note_activations,
        analysis.onset_activations,
        analysis.times,
        frame_threshold=config.frame_threshold,
        onset_threshold=config.onset_threshold,
        min_note_duration_s=config.min_note_duration_s,
        source=source or analysis.backend,
        allow_frame_only_notes=config.allow_frame_only_notes,
    )
