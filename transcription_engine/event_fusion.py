"""Fuse decoded note candidates with onsets and harmonic evidence."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .config import TranscriptionConfig
from .errors import FusionError
from .models import NoteEvent, OnsetAnalysis
from .polyphonic_analysis import filter_overtone_notes


@dataclass
class FusionResult:
    notes: list[NoteEvent]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def snap_onsets(
    notes: list[NoteEvent],
    onset_analysis: OnsetAnalysis | None,
    *,
    tolerance_s: float = 0.035,
) -> tuple[list[NoteEvent], int, list[float]]:
    """Snap note starts to nearby audio onsets, shifting the end by the same amount."""
    if onset_analysis is None or not len(onset_analysis.onset_times) or tolerance_s <= 0:
        return list(notes), 0, []
    onsets = np.asarray(onset_analysis.onset_times, dtype=np.float64)
    strengths = np.asarray(onset_analysis.strengths, dtype=np.float32)
    order = np.argsort(onsets)
    onsets = onsets[order]
    strengths = strengths[order]
    shifts: list[float] = []
    snapped_count = 0
    result: list[NoteEvent] = []
    for note in notes:
        position = int(np.searchsorted(onsets, note.start))
        choices: list[int] = []
        if position < len(onsets):
            choices.append(position)
        if position > 0:
            choices.append(position - 1)
        if not choices:
            result.append(note)
            continue
        nearest = min(choices, key=lambda index: abs(float(onsets[index]) - note.start))
        delta = float(onsets[nearest]) - note.start
        if (
            abs(delta) > tolerance_s
            or abs(delta) < 1e-4
            or float(strengths[nearest]) < 0.02
        ):
            result.append(note)
            continue
        new_start = float(onsets[nearest])
        new_end = note.end + delta
        if new_start < 0 or new_end <= new_start + 1e-4:
            result.append(note)
            continue
        shifted = note.copy_with(
            start=new_start,
            end=new_end,
            onset_strength=max(note.onset_strength, float(strengths[nearest])),
        )
        result.append(shifted)
        shifts.append(delta)
        snapped_count += 1
    return result, snapped_count, shifts


def _same_pitch_cleanup(
    notes: list[NoteEvent],
    min_duration_s: float,
    *,
    fundamental_energy: np.ndarray | None = None,
    energy_times: np.ndarray | None = None,
    continuation_gap_s: float = 0.06,
) -> tuple[list[NoteEvent], int]:
    """Resolve duplicate same-pitch events while retaining legitimate re-attacks."""
    ordered = sorted(notes, key=lambda item: (item.pitch, item.start, -item.end))
    grouped: dict[int, list[NoteEvent]] = {}
    for note in ordered:
        grouped.setdefault(note.pitch, []).append(note)
    removed = 0
    result: list[NoteEvent] = []
    energy_ok = (
        fundamental_energy is not None
        and energy_times is not None
        and len(fundamental_energy) == len(energy_times)
    )

    def has_energy_rise(previous: NoteEvent, note: NoteEvent) -> bool:
        if not energy_ok:
            # Without spectral evidence do not join two separately decoded
            # attacks; only an explicit frame-only tail can be merged.
            return True
        column = note.pitch - 21
        if not 0 <= column < fundamental_energy.shape[1]:
            return True
        before_mask = (energy_times >= note.start - 0.07) & (energy_times < note.start)
        after_mask = (energy_times >= note.start) & (
            energy_times < min(note.end, note.start + 0.07)
        )
        if not np.any(before_mask) or not np.any(after_mask):
            return True
        before = float(np.mean(fundamental_energy[before_mask, column]))
        after = float(np.mean(fundamental_energy[after_mask, column]))
        return after > max(before * 1.35, 1e-9)

    for _pitch, pitch_notes in grouped.items():
        cleaned: list[NoteEvent] = []
        for note in pitch_notes:
            if not cleaned:
                cleaned.append(note)
                continue
            previous = cleaned[-1]
            gap = note.start - previous.end
            if gap >= -1e-4 and gap <= continuation_gap_s:
                # A common Basic Pitch failure is to split one sustained note
                # into 2-4 fragments when another voice enters.  Merge a close
                # same-pitch continuation only when its own fundamental does
                # not show a fresh energy jump; a real re-attack is kept.
                frame_only = "frame_only" in note.flags
                previous_short_local = (
                    "short_local_evidence" in previous.flags
                    and not frame_only
                )
                if frame_only or (
                    energy_ok
                    and not has_energy_rise(previous, note)
                    and not previous_short_local
                ):
                    flags = tuple(dict.fromkeys((*previous.flags, *note.flags, "continuation_merged")))
                    cleaned[-1] = previous.copy_with(
                        end=max(previous.end, note.end),
                        confidence=max(previous.confidence, note.confidence),
                        onset_strength=max(previous.onset_strength, note.onset_strength),
                        velocity=max(previous.velocity, note.velocity),
                        flags=flags,
                    )
                    removed += 1
                    continue
            if gap >= -1e-4:
                cleaned.append(note)
                continue
            # Nearly identical onsets are duplicate detections. Choose the
            # stronger/longer one rather than emitting two notes.
            if abs(note.start - previous.start) <= 0.025:
                previous_score = (previous.confidence, previous.duration)
                new_score = (note.confidence, note.duration)
                if new_score > previous_score:
                    cleaned[-1] = note
                removed += 1
                continue
            # A distinct re-attack trims the previous note at the new attack.
            trimmed_end = note.start
            if trimmed_end - previous.start >= min_duration_s * 0.5:
                cleaned[-1] = previous.copy_with(end=trimmed_end)
                cleaned.append(note)
            else:
                # The older note is too short after trimming; keep the later,
                # independently articulated note.
                cleaned[-1] = note
                removed += 1
        result.extend(cleaned)
    result.sort(key=lambda item: (item.start, item.pitch, item.end))
    return result, removed


def _remove_very_short(
    notes: list[NoteEvent], min_duration_s: float, duration_s: float
) -> tuple[list[NoteEvent], int]:
    kept: list[NoteEvent] = []
    removed = 0
    for note in notes:
        start = min(max(0.0, note.start), max(0.0, duration_s))
        end = min(max(start, note.end), duration_s) if duration_s > 0 else note.end
        if end - start + 1e-9 < min_duration_s:
            removed += 1
            continue
        if abs(start - note.start) > 1e-9 or abs(end - note.end) > 1e-9:
            note = note.copy_with(start=start, end=end)
        kept.append(note)
    return kept, removed


def restrict_to_monophonic(notes: list[NoteEvent]) -> list[NoteEvent]:
    """Return a best-effort single-line reduction for the 'polyphony off' option.

    This deliberately uses a skyline/confidence rule only because the caller
    explicitly disabled polyphony.  It is not used for voice assignment.
    """
    ordered = sorted(notes, key=lambda item: (item.start, -item.pitch, -item.confidence))
    result: list[NoteEvent] = []
    for note in ordered:
        if not result or note.start >= result[-1].end - 1e-4:
            result.append(note)
            continue
        previous = result[-1]
        if note.pitch > previous.pitch or (
            note.pitch == previous.pitch and note.confidence > previous.confidence
        ):
            if note.start - previous.start > 0.03:
                result[-1] = previous.copy_with(end=note.start)
            else:
                result.pop()
            result.append(note)
        # Otherwise the existing higher/earlier line wins and the overlapped
        # lower note is intentionally omitted under the monophonic setting.
    return [note.copy_with(voice=0, flags=(*note.flags, "monophonic_selection")) for note in result]


def merge_transcription_sources(
    primary: list[NoteEvent],
    secondary: list[NoteEvent],
    *,
    minimum_secondary_confidence: float = 0.62,
    duplicate_tolerance_s: float = 0.05,
) -> tuple[list[NoteEvent], dict[str, int]]:
    """Conservative union of two note decoders.

    Secondary notes are admitted only if no primary note of the same pitch is
    nearby in time.  This is used only by callers that explicitly choose to run
    both backends; it never silently replaces primary evidence.
    """
    merged = list(primary)
    added = 0
    skipped = 0
    for candidate in sorted(secondary, key=lambda item: (item.start, item.pitch)):
        if candidate.confidence < minimum_secondary_confidence:
            skipped += 1
            continue
        duplicate = any(
            item.pitch == candidate.pitch
            and item.start < candidate.end + duplicate_tolerance_s
            and candidate.start < item.end + duplicate_tolerance_s
            for item in merged
        )
        if duplicate:
            skipped += 1
            continue
        merged.append(candidate.copy_with(flags=(*candidate.flags, "secondary_source")))
        added += 1
    merged.sort(key=lambda item: (item.start, item.pitch, item.end))
    return merged, {"secondary_added": added, "secondary_skipped": skipped}


def fuse_note_events(
    candidates: list[NoteEvent],
    onset_analysis: OnsetAnalysis | None,
    config: TranscriptionConfig,
    *,
    audio_duration_s: float,
    fundamental_energy: np.ndarray | None = None,
    energy_times: np.ndarray | None = None,
    source_merge_notes: dict[str, int] | None = None,
) -> FusionResult:
    """Apply onset refinement, duplicate cleanup, overtone filtering and limits."""
    try:
        raw_notes = [
            note
            for note in candidates
            if math.isfinite(note.start)
            and math.isfinite(note.end)
            and note.end > note.start
        ]
        notes, snapped_count, shifts = snap_onsets(
            raw_notes,
            onset_analysis,
            tolerance_s=config.onset_snap_tolerance_s,
        )
        notes, removed_short = _remove_very_short(
            notes, config.min_note_duration_s, audio_duration_s
        )
        notes, duplicate_removed = _same_pitch_cleanup(
            notes,
            config.min_note_duration_s,
            fundamental_energy=fundamental_energy,
            energy_times=energy_times,
        )
        notes, suspicions = filter_overtone_notes(
            notes,
            fundamental_energy,
            energy_times,
            start_tolerance_s=max(0.04, config.onset_snap_tolerance_s),
        )
        notes, duplicate_removed_2 = _same_pitch_cleanup(
            notes,
            config.min_note_duration_s,
            fundamental_energy=fundamental_energy,
            energy_times=energy_times,
        )
        removal_details = [item.to_dict() for item in suspicions if item.removed]
        kept_possible = [item.to_dict() for item in suspicions if not item.removed]
        removed_overtone = len(removal_details)
        if not config.polyphonic and len(notes) > 1:
            before = len(notes)
            notes = restrict_to_monophonic(notes)
            monophonic_removed = before - len(notes)
        else:
            monophonic_removed = 0
        notes.sort(key=lambda item: (item.start, item.pitch, item.end))
        diagnostics: dict[str, Any] = {
            "input_candidates": len(candidates),
            "valid_candidates": len(raw_notes),
            "output_notes": len(notes),
            "onset_snapped": int(snapped_count),
            "onset_abs_shift_mean_ms": (
                round(1000.0 * float(np.mean(np.abs(shifts))), 4) if shifts else 0.0
            ),
            "short_notes_removed": int(removed_short),
            "same_pitch_duplicates_removed": int(duplicate_removed + duplicate_removed_2),
            "overtone_candidates_removed": int(removed_overtone),
            "overtone_removed": removal_details,
            "overtone_kept_ambiguous": kept_possible,
            "monophonic_removed": int(monophonic_removed),
            "polyphonic": bool(config.polyphonic),
            "min_note_duration_s": float(config.min_note_duration_s),
        }
        if source_merge_notes:
            diagnostics.update(source_merge_notes)
        return FusionResult(notes=notes, diagnostics=diagnostics)
    except FusionError:
        raise
    except Exception as exc:
        raise FusionError(f"音符事件融合失败: {type(exc).__name__}: {exc}") from exc
