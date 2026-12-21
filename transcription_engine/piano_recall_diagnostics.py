"""Diagnostics for missed notes on the real-piano regression fixtures.

This module is intentionally diagnostic-only.  It reuses the existing
``evaluation._matched_pairs`` definition (exact MIDI pitch and absolute onset
error <= 50 ms, one-to-one maximum matching) and never rewrites evaluation
metrics.  All additional couplings -- pitch-mismatch candidates, onset-shift
candidates, musical categories and audio/model evidence -- are auxiliary
attributions that are kept separate from the official precision/recall/F1.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .ab_compare import pitch_to_name
from .diagnostics import atomic_write_text, hardware_snapshot, utc_now_iso, write_json
from .evaluation import _matched_pairs, evaluate_transcription, round_metrics
from .models import MIDI_HIGH, MIDI_LOW, MIDI_PITCH_COUNT, NoteEvent

DIAGNOSTIC_VERSION = 2
DEFAULT_THRESHOLDS = None  # populated below


@dataclass(frozen=True)
class RecallDiagnosticThresholds:
    """Explicit, documented cut-offs for descriptive miss categories."""

    onset_tolerance_s: float = 0.05
    onset_deviation_max_s: float = 0.25
    pitch_mismatch_max_semitones: int = 12
    low_velocity_max: int = 40
    short_note_max_duration_s: float = 0.08
    chord_onset_cluster_s: float = 0.035
    chord_min_notes: int = 3
    dense_onset_min_notes: int = 4
    long_note_min_duration_s: float = 0.5
    overlap_min_duration_s: float = 0.05
    duration_error_threshold_s: float = 0.10
    bass_max_pitch: int = 47
    treble_min_pitch: int = 72

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_THRESHOLDS = RecallDiagnosticThresholds()

PRIMARY_CATEGORIES = (
    "weak_or_low_velocity",
    "fast_ornament_or_short",
    "chord_inner_voice",
    "simultaneous_dense_polyphony",
    "long_or_overlapping",
    "other_unclassified",
)
CATEGORY_LABELS_ZH: dict[str, str] = {
    "weak_or_low_velocity": "弱音/低力度",
    "fast_ornament_or_short": "快速装饰音/短音符",
    "chord_inner_voice": "和弦内声部",
    "simultaneous_dense_polyphony": "同时起音密集复调",
    "long_or_overlapping": "长音/重叠音",
    "other_unclassified": "其他无法归类",
}


def _as_notes(values: Sequence[NoteEvent | dict[str, Any]]) -> list[NoteEvent]:
    notes: list[NoteEvent] = []
    for value in values:
        if isinstance(value, NoteEvent):
            notes.append(value)
        else:
            notes.append(NoteEvent.from_dict(dict(value)))
    return notes


def _round(value: float | None, digits: int = 6) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def _pitch_region(
    pitch: int, thresholds: RecallDiagnosticThresholds
) -> str:
    if pitch <= thresholds.bass_max_pitch:
        return "bass"
    if pitch >= thresholds.treble_min_pitch:
        return "treble"
    return "mid"


def _onset_clusters(
    reference: Sequence[NoteEvent], cluster_s: float
) -> list[list[int]]:
    """Group nearly simultaneous reference onsets (anchor at first onset)."""

    ordered = sorted(
        range(len(reference)),
        key=lambda index: (
            reference[index].start,
            reference[index].pitch,
            reference[index].end,
        ),
    )
    clusters: list[list[int]] = []
    current: list[int] = []
    anchor: float | None = None
    for index in ordered:
        start = float(reference[index].start)
        if anchor is None or start - anchor <= cluster_s + 1e-12:
            current.append(index)
            anchor = start if anchor is None else anchor
        else:
            if current:
                clusters.append(current)
            current = [index]
            anchor = start
    if current:
        clusters.append(current)
    return clusters


def _chord_context(
    reference: Sequence[NoteEvent], thresholds: RecallDiagnosticThresholds
) -> tuple[list[int], list[str]]:
    sizes = [1] * len(reference)
    positions = ["solo"] * len(reference)
    for cluster in _onset_clusters(reference, thresholds.chord_onset_cluster_s):
        size = len(cluster)
        pitches = [int(reference[index].pitch) for index in cluster]
        lowest, highest = min(pitches), max(pitches)
        for index in cluster:
            sizes[index] = size
            pitch = int(reference[index].pitch)
            if size == 1:
                position = "solo"
            elif lowest == highest:
                position = "unison"
            elif pitch == lowest:
                position = "lowest"
            elif pitch == highest:
                position = "highest"
            else:
                position = "inner"
            positions[index] = position
    return sizes, positions


def _overlap_context(
    reference: Sequence[NoteEvent],
) -> tuple[list[float], list[int]]:
    """Return maximum overlap seconds and count of notes already sounding."""

    n = len(reference)
    max_overlaps = [0.0] * n
    overlap_at_onset = [0] * n
    if n == 0:
        return max_overlaps, overlap_at_onset
    order = sorted(range(n), key=lambda index: (reference[index].start, reference[index].end))
    for position, index in enumerate(order):
        note = reference[index]
        for other_index in order[position + 1 :]:
            other = reference[other_index]
            if other.start >= note.end - 1e-12:
                break
            overlap = min(note.end, other.end) - other.start
            if overlap > max_overlaps[index]:
                max_overlaps[index] = max(0.0, float(overlap))
            if overlap > max_overlaps[other_index]:
                max_overlaps[other_index] = max(0.0, float(overlap))
    starts = np.asarray([note.start for note in reference], dtype=np.float64)
    ends = np.asarray([note.end for note in reference], dtype=np.float64)
    for index, note in enumerate(reference):
        start = float(note.start)
        overlap_at_onset[index] = int(
            np.count_nonzero(
                (starts < start - 1e-9) & (ends > start + 1e-9)
            )
        )
    return max_overlaps, overlap_at_onset


def _pitch_mismatch_links(
    reference: Sequence[NoteEvent],
    estimate: Sequence[NoteEvent],
    reference_indices: Sequence[int],
    estimate_indices: Sequence[int],
    thresholds: RecallDiagnosticThresholds,
) -> dict[int, dict[str, Any]]:
    """One-to-one candidate links for same-onset, wrong-pitch detections."""

    if not reference_indices or not estimate_indices:
        return {}
    invalid = 1.0e6
    cost = np.full(
        (len(reference_indices), len(estimate_indices)), invalid, dtype=np.float64
    )
    for row, ref_index in enumerate(reference_indices):
        ref_note = reference[ref_index]
        for column, est_index in enumerate(estimate_indices):
            est_note = estimate[est_index]
            pitch_difference = int(est_note.pitch) - int(ref_note.pitch)
            onset_difference = abs(float(est_note.start) - float(ref_note.start))
            if (
                pitch_difference != 0
                and abs(pitch_difference) <= thresholds.pitch_mismatch_max_semitones
                and onset_difference <= thresholds.onset_tolerance_s + 1e-12
            ):
                cost[row, column] = onset_difference + 0.001 * abs(pitch_difference)
    rows, columns = linear_sum_assignment(cost)
    links: dict[int, dict[str, Any]] = {}
    for row, column in zip(rows, columns):
        if cost[row, column] >= invalid:
            continue
        ref_index = reference_indices[int(row)]
        est_index = estimate_indices[int(column)]
        ref_note, est_note = reference[ref_index], estimate[est_index]
        pitch_difference = int(est_note.pitch) - int(ref_note.pitch)
        onset_difference = float(est_note.start) - float(ref_note.start)
        links[ref_index] = {
            "kind": "pitch_mismatch_candidate",
            "estimated_note_index": int(est_index),
            "estimated_pitch": int(est_note.pitch),
            "pitch_difference_semitones": int(pitch_difference),
            "estimated_start_s": _round(est_note.start),
            "onset_error_ms": _round(onset_difference * 1000.0, 3),
            "onset_abs_error_ms": _round(abs(onset_difference) * 1000.0, 3),
        }
    return links


def _onset_deviation_links(
    reference: Sequence[NoteEvent],
    estimate: Sequence[NoteEvent],
    reference_indices: Sequence[int],
    estimate_indices: Sequence[int],
    thresholds: RecallDiagnosticThresholds,
) -> dict[int, dict[str, Any]]:
    """One-to-one candidate links for same-pitch detections outside tolerance."""

    if not reference_indices or not estimate_indices:
        return {}
    invalid = 1.0e6
    cost = np.full(
        (len(reference_indices), len(estimate_indices)), invalid, dtype=np.float64
    )
    for row, ref_index in enumerate(reference_indices):
        ref_note = reference[ref_index]
        for column, est_index in enumerate(estimate_indices):
            est_note = estimate[est_index]
            if ref_note.pitch != est_note.pitch:
                continue
            onset_difference = abs(float(est_note.start) - float(ref_note.start))
            if (
                thresholds.onset_tolerance_s + 1e-12
                < onset_difference
                <= thresholds.onset_deviation_max_s + 1e-12
            ):
                cost[row, column] = onset_difference
    rows, columns = linear_sum_assignment(cost)
    links: dict[int, dict[str, Any]] = {}
    for row, column in zip(rows, columns):
        if cost[row, column] >= invalid:
            continue
        ref_index = reference_indices[int(row)]
        est_index = estimate_indices[int(column)]
        ref_note, est_note = reference[ref_index], estimate[est_index]
        onset_difference = float(est_note.start) - float(ref_note.start)
        links[ref_index] = {
            "kind": "onset_deviation_candidate",
            "estimated_note_index": int(est_index),
            "estimated_pitch": int(est_note.pitch),
            "estimated_start_s": _round(est_note.start),
            "estimated_duration_ms": _round(est_note.duration * 1000.0, 3),
            "onset_error_ms": _round(onset_difference * 1000.0, 3),
            "onset_abs_error_ms": _round(abs(onset_difference) * 1000.0, 3),
        }
    return links


def _summarize_values(values: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(list(values), dtype=np.float64)
    if not len(array):
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p10": None,
            "p90": None,
            "min": None,
            "max": None,
        }
    return {
        "count": int(len(array)),
        "mean": _round(float(np.mean(array)), 6),
        "median": _round(float(np.median(array)), 6),
        "p10": _round(float(np.percentile(array, 10)), 6),
        "p90": _round(float(np.percentile(array, 90)), 6),
        "min": _round(float(np.min(array)), 6),
        "max": _round(float(np.max(array)), 6),
    }


def _bucket(
    outcomes: Sequence[dict[str, Any]],
    bucket_name: Callable[[dict[str, Any]], str],
    labels: Sequence[str],
) -> list[dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {
        label: {"label": label, "reference_notes": 0, "matched": 0, "missed": 0}
        for label in labels
    }
    for outcome in outcomes:
        label = bucket_name(outcome)
        if label not in table:
            table[label] = {
                "label": label,
                "reference_notes": 0,
                "matched": 0,
                "missed": 0,
            }
        row = table[label]
        row["reference_notes"] += 1
        row["matched" if outcome["status"] == "matched" else "missed"] += 1
    rows: list[dict[str, Any]] = []
    for label in labels:
        row = table.pop(label)
        rows.append(_finish_bucket(row))
    for label in sorted(table):
        rows.append(_finish_bucket(table[label]))
    return rows


def _finish_bucket(row: dict[str, Any]) -> dict[str, Any]:
    total = int(row["reference_notes"])
    matched = int(row["matched"])
    row["missed"] = int(row["missed"])
    row["recall"] = _round(matched / total, 6) if total else None
    return row


def _velocity_bucket(velocity: int) -> str:
    if velocity <= 40:
        return "<=40"
    if velocity <= 60:
        return "41-60"
    if velocity <= 80:
        return "61-80"
    if velocity <= 100:
        return "81-100"
    return "101-127"


def _duration_bucket(duration_s: float) -> str:
    if duration_s <= 0.04:
        return "<=40 ms"
    if duration_s <= 0.06:
        return "40-60 ms"
    if duration_s <= 0.08:
        return "60-80 ms"
    if duration_s <= 0.12:
        return "80-120 ms"
    if duration_s <= 0.25:
        return "120-250 ms"
    if duration_s <= 0.50:
        return "250-500 ms"
    return ">500 ms"


def _cluster_bucket(size: int) -> str:
    if size <= 1:
        return "1"
    if size == 2:
        return "2"
    if size == 3:
        return "3"
    if size <= 5:
        return "4-5"
    return "6+"


def _overlap_count_bucket(count: int) -> str:
    if count <= 0:
        return "0"
    if count == 1:
        return "1"
    if count == 2:
        return "2"
    return "3+"


def _max_overlap_bucket(seconds: float) -> str:
    if seconds < 0.02:
        return "<20 ms"
    if seconds < 0.05:
        return "20-50 ms"
    if seconds < 0.10:
        return "50-100 ms"
    if seconds < 0.25:
        return "100-250 ms"
    return ">=250 ms"


def _build_strata(outcomes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "pitch_region": _bucket(
            outcomes,
            lambda item: item["pitch_region"],
            ["bass", "mid", "treble"],
        ),
        "velocity": _bucket(
            outcomes,
            lambda item: _velocity_bucket(int(item["velocity"])),
            ["<=40", "41-60", "61-80", "81-100", "101-127"],
        ),
        "duration": _bucket(
            outcomes,
            lambda item: _duration_bucket(float(item["duration_ms"]) / 1000.0),
            [
                "<=40 ms",
                "40-60 ms",
                "60-80 ms",
                "80-120 ms",
                "120-250 ms",
                "250-500 ms",
                ">500 ms",
            ],
        ),
        "chord_position": _bucket(
            outcomes,
            lambda item: item["chord_position"],
            ["solo", "lowest", "inner", "highest", "unison"],
        ),
        "onset_cluster_size": _bucket(
            outcomes,
            lambda item: _cluster_bucket(int(item["simultaneous_onset_cluster_size"])),
            ["1", "2", "3", "4-5", "6+"],
        ),
        "overlap_at_onset_count": _bucket(
            outcomes,
            lambda item: _overlap_count_bucket(int(item["overlap_at_onset_count"])),
            ["0", "1", "2", "3+"],
        ),
        "max_overlap": _bucket(
            outcomes,
            lambda item: _max_overlap_bucket(float(item["max_overlap_s"])),
            ["<20 ms", "20-50 ms", "50-100 ms", "100-250 ms", ">=250 ms"],
        ),
    }


def _summarize_pair_errors(outcomes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    matched = [item for item in outcomes if item["status"] == "matched"]
    onset_abs = [float(item["onset_abs_error_ms"]) for item in matched]
    onset_signed = [float(item["onset_error_ms"]) for item in matched]
    duration_signed = [float(item["duration_error_ms"]) for item in matched]
    duration_abs = [abs(value) for value in duration_signed]
    offset_signed = [float(item["offset_error_ms"]) for item in matched]
    offset_abs = [abs(value) for value in offset_signed]
    onset_bins = {
        "0-10 ms": sum(1 for value in onset_abs if value <= 10.0),
        ">10-25 ms": sum(1 for value in onset_abs if 10.0 < value <= 25.0),
        ">25-50 ms": sum(1 for value in onset_abs if 25.0 < value <= 50.0),
        ">50 ms": sum(1 for value in onset_abs if value > 50.0),
    }
    return {
        "onset_abs_error_ms": _summarize_values(onset_abs),
        "onset_signed_error_ms": _summarize_values(onset_signed),
        "duration_abs_error_ms": _summarize_values(duration_abs),
        "duration_signed_error_ms": _summarize_values(duration_signed),
        "release_offset_abs_error_ms": _summarize_values(offset_abs),
        "release_offset_signed_error_ms": _summarize_values(offset_signed),
        "onset_abs_error_bins": onset_bins,
        "duration_error_over_50ms": sum(1 for value in duration_abs if value > 50.0),
        "duration_error_over_100ms": sum(1 for value in duration_abs if value > 100.0),
        "release_offset_over_50ms": sum(1 for value in offset_abs if value > 50.0),
        "release_offset_over_100ms": sum(1 for value in offset_abs if value > 100.0),
    }


def _decoded_evidence(
    reference: Sequence[NoteEvent],
    decoded_notes: Sequence[NoteEvent],
    thresholds: RecallDiagnosticThresholds,
) -> dict[int, dict[str, Any]]:
    pairs = _matched_pairs(
        reference, decoded_notes, onset_tolerance_s=thresholds.onset_tolerance_s
    )
    evidence: dict[int, dict[str, Any]] = {}
    for ref_index, decoded_index in pairs:
        note = decoded_notes[decoded_index]
        evidence[ref_index] = {
            "decoded_candidate_index": int(decoded_index),
            "decoded_candidate": {
                "pitch": int(note.pitch),
                "start_s": _round(note.start),
                "end_s": _round(note.end),
                "duration_ms": _round(note.duration * 1000.0, 3),
                "confidence": _round(note.confidence),
                "onset_strength": _round(note.onset_strength),
                "flags": list(note.flags),
            },
        }
    return evidence


_TRACE_MATCH_INVALID = 1.0e9


def _trace_note_payload(note: NoteEvent) -> dict[str, Any]:
    return {
        "pitch": int(note.pitch),
        "start_s": _round(note.start),
        "end_s": _round(note.end),
        "duration_ms": _round(note.duration * 1000.0, 3),
        "confidence": _round(note.confidence),
        "onset_strength": _round(note.onset_strength),
        "flags": list(note.flags),
    }


def _trace_stage_match_cost(
    previous: NoteEvent, current: NoteEvent, stage: str
) -> float:
    """Cost for a one-to-one identity transfer; pitch is never rematched."""

    if previous.pitch != current.pitch:
        return _TRACE_MATCH_INVALID
    if previous is current:
        return 0.0
    start_delta = abs(float(previous.start) - float(current.start))
    end_delta = abs(float(previous.end) - float(current.end))
    duration_delta = abs(float(previous.duration) - float(current.duration))
    if stage == "onset_snapped":
        return 100.0 * duration_delta + 50.0 * start_delta
    if stage.startswith("same_pitch_cleanup"):
        return (
            100.0 * start_delta
            + 2.0 * end_delta
            + 0.01 * abs(float(previous.confidence) - float(current.confidence))
        )
    if stage == "voice_assignment_output":
        return (
            1000.0 * start_delta
            + 100.0 * end_delta
            + 0.001
            * abs(float(previous.voice_confidence) - float(current.voice_confidence))
        )
    return (
        100.0 * start_delta
        + 20.0 * end_delta
        + 0.001 * len(set(previous.flags) ^ set(current.flags))
    )


def _trace_default_disposition(stage: str) -> str:
    if stage == "validated":
        return "invalid_note_bounds"
    if stage == "very_short_filtered":
        return "filtered_very_short"
    if stage == "overtone_filtered":
        return "filtered_overtone"
    if stage == "monophonic_restricted":
        return "filtered_monophonic_overlap"
    if stage == "voice_assignment_output":
        return "voice_assignment_unassigned"
    # A same-pitch cleanup loss without its own trace event cannot distinguish
    # a continuation merge from duplicate replacement, so keep it unknown.
    return "unknown"


def trace_decoded_candidate_stages(
    decoded_notes: Sequence[NoteEvent | dict[str, Any]],
    stage_snapshots: Sequence[dict[str, Any]],
    result_notes: Sequence[NoteEvent | dict[str, Any]],
) -> dict[str, Any]:
    """Trace every decoded candidate one-to-one into the final raw result notes.

    The trace ends at ``result.notes`` (fusion and voice assignment only).
    Cleanup variants and MIDI export happen after that point and are therefore
    never reported as loss stages.  Candidate snapshots contain in-memory
    ``NoteEvent`` objects and are never serialised; the returned mapping is
    JSON-compatible.
    """

    decoded = _as_notes(decoded_notes)
    final_notes = _as_notes(result_notes)
    stages: list[dict[str, Any]] = []
    for raw_stage in stage_snapshots:
        stages.append(
            {
                "stage": str(raw_stage["stage"]),
                "notes": _as_notes(raw_stage.get("notes", [])),
                "dropped": list(raw_stage.get("dropped", [])),
                "details": dict(raw_stage.get("details", {})),
            }
        )
    if not stages or stages[0]["stage"] != "decoded_candidates":
        stages.insert(0, {"stage": "decoded_candidates", "notes": list(decoded)})
    if len(stages[0]["notes"]) != len(decoded) or any(
        left.to_dict() != right.to_dict()
        for left, right in zip(stages[0]["notes"], decoded)
    ):
        raise ValueError("candidate trace snapshots do not start at decoded_notes")
    # Keep the original objects so explicit dropped-note references resolve.
    stages[0]["notes"] = list(decoded)

    result_signature = [note.to_dict() for note in final_notes]
    if not stages or [note.to_dict() for note in stages[-1]["notes"]] != result_signature:
        stages.append(
            {
                "stage": "result_notes",
                "notes": list(final_notes),
                "dropped": [],
                "details": {"appended_for_verification": True},
            }
        )

    candidates: list[dict[str, Any]] = []
    for index, note in enumerate(decoded):
        candidates.append(
            {
                "candidate_index": int(index),
                "decoded": _trace_note_payload(note),
                "status": None,
                "loss_stage": None,
                "last_stage_present": "decoded_candidates",
                "disposition": None,
                "reason": None,
                "related_candidate_index": None,
                "loss_detail": {},
                "result_notes_index": None,
                "result_note": None,
                "unknown": False,
            }
        )

    previous_notes = stages[0]["notes"]
    candidate_by_note_id = {
        id(note): index for index, note in enumerate(previous_notes)
    }
    previous_candidate_ids: list[int | None] = list(range(len(previous_notes)))
    stage_counts: list[dict[str, Any]] = [
        {
            "stage": "decoded_candidates",
            "input_notes": None,
            "output_notes": len(previous_notes),
            "lost_candidate_indices": [],
            "mapping_issues": [],
        }
    ]
    mapping_issues: list[str] = []

    def mark_lost(
        candidate_index: int,
        stage_name: str,
        drop: dict[str, Any] | None,
    ) -> None:
        candidate = candidates[candidate_index]
        disposition = (
            str(drop.get("disposition"))
            if drop is not None and drop.get("disposition")
            else _trace_default_disposition(stage_name)
        )
        related_index = None
        related_note = (drop or {}).get("related_note")
        if related_note is not None:
            for previous_index, previous_note in enumerate(previous_notes):
                if previous_note is related_note:
                    related_index = previous_candidate_ids[previous_index]
                    break
            if related_index is None:
                # A continuation may merge into a copy created by an earlier
                # merge in this same cleanup pass.  That copy is not in the
                # stage-input snapshot, so resolve it through the unique
                # same-pitch, same-start representative instead.
                matching = [
                    previous_index
                    for previous_index, previous_note in enumerate(previous_notes)
                    if previous_note.pitch == related_note.pitch
                    and abs(float(previous_note.start) - float(related_note.start))
                    <= 1e-6
                ]
                if len(matching) == 1:
                    related_index = previous_candidate_ids[matching[0]]
        detail = {
            key: value
            for key, value in (drop or {}).items()
            if key
            not in {"note", "related_note", "disposition", "reason"}
        }
        candidate.update(
            {
                "status": "lost_before_result_notes",
                "loss_stage": stage_name,
                "last_stage_present": previous_stage_name,
                "disposition": disposition,
                "reason": (drop or {}).get("reason"),
                "related_candidate_index": related_index,
                "loss_detail": detail,
                "unknown": disposition == "unknown",
            }
        )

    previous_stage_name = stages[0]["stage"]
    for stage in stages[1:]:
        stage_name = stage["stage"]
        stage_notes = stage["notes"]
        dropped_by_previous_index: dict[int, dict[str, Any]] = {}
        for drop in stage["dropped"]:
            dropped_note = drop.get("note")
            previous_index = candidate_by_note_id.get(id(dropped_note))
            if previous_index is None:
                mapping_issues.append(
                    f"{stage_name}: dropped note does not match the previous stage"
                )
                continue
            dropped_by_previous_index[previous_index] = drop

        alive_indices = [
            index
            for index in range(len(previous_notes))
            if index not in dropped_by_previous_index
            and previous_candidate_ids[index] is not None
        ]
        output_mapping: dict[int, int] = {}
        if alive_indices and stage_notes:
            costs = np.full(
                (len(alive_indices), len(stage_notes)),
                _TRACE_MATCH_INVALID,
                dtype=np.float64,
            )
            for row, previous_index in enumerate(alive_indices):
                for column, current_note in enumerate(stage_notes):
                    costs[row, column] = _trace_stage_match_cost(
                        previous_notes[previous_index], current_note, stage_name
                    )
            rows, columns = linear_sum_assignment(costs)
            for row, column in zip(rows, columns):
                if costs[row, column] < _TRACE_MATCH_INVALID:
                    output_mapping[int(column)] = alive_indices[int(row)]

        lost_here: list[int] = []
        for previous_index, drop in dropped_by_previous_index.items():
            candidate_index = previous_candidate_ids[previous_index]
            if candidate_index is not None:
                mark_lost(candidate_index, stage_name, drop)
                lost_here.append(candidate_index)

        mapped_previous = set(output_mapping.values())
        for previous_index in alive_indices:
            if previous_index in mapped_previous:
                continue
            candidate_index = previous_candidate_ids[previous_index]
            if candidate_index is not None:
                mark_lost(candidate_index, stage_name, None)
                lost_here.append(candidate_index)

        unmapped_outputs = [
            index for index in range(len(stage_notes)) if index not in output_mapping
        ]
        if unmapped_outputs:
            mapping_issues.append(
                f"{stage_name}: {len(unmapped_outputs)} output note(s) have no candidate"
            )
        stage_counts.append(
            {
                "stage": stage_name,
                "input_notes": len(previous_notes),
                "output_notes": len(stage_notes),
                "lost_candidate_indices": sorted(lost_here),
                "mapping_issues": (
                    [mapping_issues[-1]] if unmapped_outputs else []
                ),
            }
        )

        previous_notes = stage_notes
        new_candidate_ids: list[int | None] = [None] * len(stage_notes)
        for column, previous_index in output_mapping.items():
            new_candidate_ids[column] = previous_candidate_ids[previous_index]
        previous_candidate_ids = new_candidate_ids
        candidate_by_note_id = {
            id(note): index for index, note in enumerate(previous_notes)
        }
        previous_stage_name = stage_name

    for result_index, candidate_index in enumerate(previous_candidate_ids):
        if candidate_index is None:
            continue
        candidate = candidates[candidate_index]
        if candidate["status"] is not None:
            continue
        candidate.update(
            {
                "status": "reached_result_notes",
                "last_stage_present": previous_stage_name,
                "disposition": "reached_result_notes",
                "result_notes_index": int(result_index),
                "result_note": _trace_note_payload(previous_notes[result_index]),
            }
        )

    reached = sum(
        1 for item in candidates if item["status"] == "reached_result_notes"
    )
    lost = sum(
        1
        for item in candidates
        if item["status"] == "lost_before_result_notes"
    )
    if reached + lost != len(candidates) or any(
        item["status"] is None for item in candidates
    ):
        mapping_issues.append("not every candidate received a final disposition")
    unknown_count = sum(1 for item in candidates if item.get("unknown") is True)
    by_loss_stage = Counter(
        item["loss_stage"]
        for item in candidates
        if item["status"] == "lost_before_result_notes"
    )
    by_disposition = Counter(
        item["disposition"]
        for item in candidates
        if item["disposition"] is not None
    )
    return {
        "scope": (
            "decoded_candidate_index -> fusion stages -> voice assignment -> "
            "result.notes (raw/off); cleanup variants and MIDI export are not "
            "loss stages"
        ),
        "stage_order": [stage["stage"] for stage in stages],
        "stage_counts": stage_counts,
        "summary": {
            "total_candidates": len(candidates),
            "reached_result_notes": reached,
            "lost_before_result_notes": lost,
            "unknown_candidates": unknown_count,
            "by_loss_stage": dict(sorted(by_loss_stage.items())),
            "by_disposition": dict(sorted(by_disposition.items())),
            "mapping_complete": not mapping_issues and reached + lost == len(candidates),
            "mapping_issues": mapping_issues,
            "result_notes_match_trace_endpoint": (
                [note.to_dict() for note in previous_notes] == result_signature
            ),
        },
        "candidates": candidates,
    }


def diagnose_note_recall(
    reference_notes: Sequence[NoteEvent | dict[str, Any]],
    estimated_notes: Sequence[NoteEvent | dict[str, Any]],
    *,
    thresholds: RecallDiagnosticThresholds | None = None,
    decoded_notes: Sequence[NoteEvent | dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a one-to-one diagnostic breakdown without changing metrics.

    The official matched set is the one produced by
    :func:`transcription_engine.evaluation._matched_pairs`.  Pitch-mismatch and
    onset-deviation links are *hypotheses* over the still-unmatched notes and
    are never added to the official match count.
    """

    limits = thresholds or DEFAULT_THRESHOLDS
    reference = _as_notes(reference_notes)
    estimate = _as_notes(estimated_notes)
    official_pairs = _matched_pairs(
        reference, estimate, onset_tolerance_s=limits.onset_tolerance_s
    )
    reference_to_estimate = {int(i): int(j) for i, j in official_pairs}
    estimate_to_reference = {int(j): int(i) for i, j in official_pairs}
    if len(reference_to_estimate) != len(official_pairs) or len(
        estimate_to_reference
    ) != len(official_pairs):
        raise RuntimeError("official diagnostic matching was not one-to-one")

    missed_indices = [
        index for index in range(len(reference)) if index not in reference_to_estimate
    ]
    extra_indices = [
        index for index in range(len(estimate)) if index not in estimate_to_reference
    ]

    pitch_links = _pitch_mismatch_links(
        reference, estimate, missed_indices, extra_indices, limits
    )
    used_extras_for_pitch = {
        int(link["estimated_note_index"]) for link in pitch_links.values()
    }
    remaining_missed = [index for index in missed_indices if index not in pitch_links]
    remaining_extras = [
        index for index in extra_indices if index not in used_extras_for_pitch
    ]
    onset_links = _onset_deviation_links(
        reference, estimate, remaining_missed, remaining_extras, limits
    )
    links: dict[int, dict[str, Any]] = {**pitch_links, **onset_links}
    links_by_extra: dict[int, dict[str, Any]] = {
        int(link["estimated_note_index"]): {
            "kind": link["kind"],
            "reference_index": index,
        }
        for index, link in links.items()
    }
    decoded_evidence = (
        _decoded_evidence(reference, _as_notes(decoded_notes), limits)
        if decoded_notes is not None
        else None
    )

    cluster_sizes, chord_positions = _chord_context(reference, limits)
    max_overlaps, overlap_at_onset = _overlap_context(reference)

    outcomes: list[dict[str, Any]] = []
    for index, note in enumerate(reference):
        pitch = int(note.pitch)
        outcome: dict[str, Any] = {
            "reference_index": int(index),
            "pitch": pitch,
            "pitch_name": pitch_to_name(pitch),
            "start_s": _round(note.start),
            "end_s": _round(note.end),
            "duration_ms": _round(note.duration * 1000.0, 3),
            "velocity": int(note.velocity),
            "voice": int(note.voice),
            "flags": list(note.flags),
            "pitch_region": _pitch_region(pitch, limits),
            "simultaneous_onset_cluster_size": int(cluster_sizes[index]),
            "chord_position": chord_positions[index],
            "max_overlap_s": _round(max_overlaps[index], 6),
            "overlap_at_onset_count": int(overlap_at_onset[index]),
        }
        estimate_index = reference_to_estimate.get(index)
        if estimate_index is not None:
            detected = estimate[estimate_index]
            onset_difference = float(detected.start) - float(note.start)
            duration_difference = float(detected.duration) - float(note.duration)
            offset_difference = float(detected.end) - float(note.end)
            outcome.update(
                {
                    "status": "matched",
                    "matched_estimate_index": int(estimate_index),
                    "matched_estimate_pitch": int(detected.pitch),
                    "onset_error_ms": _round(onset_difference * 1000.0, 3),
                    "onset_abs_error_ms": _round(abs(onset_difference) * 1000.0, 3),
                    "duration_error_ms": _round(duration_difference * 1000.0, 3),
                    "duration_abs_error_ms": _round(
                        abs(duration_difference) * 1000.0, 3
                    ),
                    "offset_error_ms": _round(offset_difference * 1000.0, 3),
                    "offset_abs_error_ms": _round(
                        abs(offset_difference) * 1000.0, 3
                    ),
                    "detection_hypothesis": None,
                    "miss_categories": [],
                    "miss_primary_category": None,
                }
            )
        else:
            categories: list[str] = []
            if int(note.velocity) <= limits.low_velocity_max:
                categories.append("weak_or_low_velocity")
            if (
                float(note.duration) <= limits.short_note_max_duration_s
                or "ornament" in note.flags
            ):
                categories.append("fast_ornament_or_short")
            if (
                int(cluster_sizes[index]) >= limits.chord_min_notes
                and chord_positions[index] == "inner"
            ):
                categories.append("chord_inner_voice")
            if int(cluster_sizes[index]) >= limits.dense_onset_min_notes:
                categories.append("simultaneous_dense_polyphony")
            if (
                float(note.duration) >= limits.long_note_min_duration_s
                or max_overlaps[index] >= limits.overlap_min_duration_s
            ):
                categories.append("long_or_overlapping")
            primary = next(
                (category for category in PRIMARY_CATEGORIES if category in categories),
                "other_unclassified",
            )
            outcome.update(
                {
                    "status": "missed",
                    "matched_estimate_index": None,
                    "matched_estimate_pitch": None,
                    "detection_hypothesis": links.get(index),
                    "miss_categories": categories,
                    "miss_primary_category": primary,
                }
            )
            if decoded_evidence is not None:
                decoded_item = decoded_evidence.get(index)
                outcome["basic_pitch_decoded_candidate"] = decoded_item
                outcome["decoded_candidate_outcome"] = (
                    "decoded_candidate_not_matched_in_raw_output"
                    if decoded_item is not None
                    else "no_decoded_candidate"
                )
        outcomes.append(outcome)

    estimated_outcomes: list[dict[str, Any]] = []
    for index, note in enumerate(estimate):
        reference_index = estimate_to_reference.get(index)
        estimated_outcomes.append(
            {
                "estimated_index": int(index),
                "pitch": int(note.pitch),
                "pitch_name": pitch_to_name(int(note.pitch)),
                "start_s": _round(note.start),
                "end_s": _round(note.end),
                "duration_ms": _round(note.duration * 1000.0, 3),
                "velocity": int(note.velocity),
                "confidence": _round(note.confidence),
                "voice": int(note.voice),
                "status": "matched" if reference_index is not None else "extra",
                "matched_reference_index": reference_index,
                "diagnostic_link": links_by_extra.get(index),
            }
        )

    matched_outcomes = [item for item in outcomes if item["status"] == "matched"]
    missed_outcomes = [item for item in outcomes if item["status"] == "missed"]
    hypothesis_counts = {
        "pitch_mismatch_candidate": sum(
            1
            for item in missed_outcomes
            if item["detection_hypothesis"]
            and item["detection_hypothesis"]["kind"] == "pitch_mismatch_candidate"
        ),
        "onset_deviation_candidate": sum(
            1
            for item in missed_outcomes
            if item["detection_hypothesis"]
            and item["detection_hypothesis"]["kind"] == "onset_deviation_candidate"
        ),
        "no_candidate_hypothesis": sum(
            1 for item in missed_outcomes if item["detection_hypothesis"] is None
        ),
    }
    multilabel_counts = {
        category: sum(1 for item in missed_outcomes if category in item["miss_categories"])
        for category in PRIMARY_CATEGORIES
        if category != "other_unclassified"
    }
    primary_counts = {
        category: sum(
            1 for item in missed_outcomes if item["miss_primary_category"] == category
        )
        for category in PRIMARY_CATEGORIES
    }
    summary: dict[str, Any] = {
        "reference_notes": len(reference),
        "estimated_notes": len(estimate),
        "matched_notes": len(matched_outcomes),
        "missed_reference_notes": len(missed_outcomes),
        "extra_estimated_notes": len(estimate) - len(matched_outcomes),
        "count_identity": {
            "matched_plus_missed_equals_reference": (
                len(matched_outcomes) + len(missed_outcomes) == len(reference)
            ),
            "matched_plus_extra_equals_estimated": (
                len(matched_outcomes)
                + len(estimated_outcomes)
                - len(matched_outcomes)
                == len(estimate)
            ),
            "reference_indices_are_one_to_one": (
                len(reference_to_estimate) == len(official_pairs)
                and len(reference_to_estimate) == len(set(reference_to_estimate.values()))
            ),
        },
        "official_matching_definition": (
            "exact MIDI pitch and absolute onset error <= "
            f"{limits.onset_tolerance_s:g} s, maximum-cardinality one-to-one "
            "matching (reuses evaluation._matched_pairs)"
        ),
        "hypothesis_definition": (
            "pitch-mismatch and onset-deviation links are disjoint auxiliary "
            "candidates over unused notes; they are not counted as matches"
        ),
        "miss_hypothesis_counts": hypothesis_counts,
        "miss_multilabel_category_counts": multilabel_counts,
        "miss_primary_category_counts": primary_counts,
        "category_tag_priority": list(PRIMARY_CATEGORIES),
        "pitch_region_reference_counts": dict(
            Counter(item["pitch_region"] for item in outcomes)
        ),
        "pitch_region_missed_counts": dict(
            Counter(item["pitch_region"] for item in missed_outcomes)
        ),
        "pair_error_summary": _summarize_pair_errors(outcomes),
        "strata": _build_strata(outcomes),
    }
    if decoded_evidence is not None:
        summary["decoded_stage_counts"] = {
            "missed_with_decoded_candidate": sum(
                1
                for item in missed_outcomes
                if item.get("decoded_candidate_outcome")
                == "decoded_candidate_not_matched_in_raw_output"
            ),
            "missed_without_decoded_candidate": sum(
                1
                for item in missed_outcomes
                if item.get("decoded_candidate_outcome") == "no_decoded_candidate"
            ),
        }
    return {
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "thresholds": limits.to_dict(),
        "summary": summary,
        "reference_notes": outcomes,
        "estimated_notes": estimated_outcomes,
    }


def _window_values(
    times: np.ndarray,
    values: np.ndarray,
    start: float,
    end: float,
) -> tuple[np.ndarray, bool]:
    mask = (times >= start - 1e-9) & (times <= end + 1e-9)
    selected = values[mask]
    if len(selected):
        return selected, False
    if not len(times):
        return np.asarray([], dtype=values.dtype), True
    midpoint = 0.5 * (start + end)
    nearest = int(np.argmin(np.abs(times - midpoint)))
    return values[nearest : nearest + 1], True


def _window_fallback_diagnostic(
    times: np.ndarray,
    values: np.ndarray,
    start: float,
    end: float,
) -> dict[str, Any] | None:
    """Describe a nearest-frame fallback without treating it as window evidence."""

    if not len(times):
        return None
    midpoint = 0.5 * (start + end)
    nearest = int(np.argmin(np.abs(times - midpoint)))
    return {
        "nearest_frame_index": nearest,
        "frame_time_s": _round(float(times[nearest])),
        "offset_from_window_s": _round(float(times[nearest]) - float(start)),
        "peak": _round(float(values[nearest])),
        "mean": _round(float(values[nearest])),
        "excluded_from_threshold": True,
    }


def _local_audio_energy(
    samples: np.ndarray,
    sample_rate: int,
    start: float,
    end: float,
    track_rms_db: float,
) -> dict[str, Any]:
    left = max(0, int(round(start * sample_rate)))
    right = min(len(samples), int(round(end * sample_rate)))
    if right <= left:
        right = min(len(samples), left + 1)
    if left >= len(samples) or right <= left:
        return {
            "window_start_s": _round(start),
            "window_end_s": _round(end),
            "rms_dbfs": None,
            "rms_relative_to_track_db": None,
            "peak_dbfs": None,
        }
    segment = np.asarray(samples[left:right], dtype=np.float64)
    rms = float(np.sqrt(np.mean(segment * segment)))
    peak = float(np.max(np.abs(segment)))
    rms_db = 20.0 * math.log10(max(rms, 1e-12))
    peak_db = 20.0 * math.log10(max(peak, 1e-12))
    return {
        "window_start_s": _round(left / sample_rate),
        "window_end_s": _round(right / sample_rate),
        "rms_dbfs": _round(rms_db, 3),
        "rms_relative_to_track_db": _round(rms_db - track_rms_db, 3),
        "peak_dbfs": _round(peak_db, 3),
    }


def compute_note_evidence(
    reference_notes: Sequence[NoteEvent | dict[str, Any]],
    *,
    samples: np.ndarray,
    sample_rate: int,
    pitch_times: np.ndarray,
    note_activations: np.ndarray | None,
    onset_activations: np.ndarray | None,
    fundamental_energy: np.ndarray | None,
    frame_threshold: float,
    onset_threshold: float,
    note_window_s: float = 0.15,
    onset_window_s: float = 0.05,
) -> list[dict[str, Any]]:
    """Attach local audio, CQT and Basic Pitch activation evidence per note."""

    reference = _as_notes(reference_notes)
    times = np.asarray(pitch_times, dtype=np.float64)
    sample_array = np.asarray(samples, dtype=np.float32)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    track_rms = (
        float(np.sqrt(np.mean(np.asarray(sample_array, dtype=np.float64) ** 2)))
        if len(sample_array)
        else 0.0
    )
    track_rms_db = 20.0 * math.log10(max(track_rms, 1e-12))

    note_array = (
        np.asarray(note_activations, dtype=np.float32)
        if note_activations is not None
        else None
    )
    onset_array = (
        np.asarray(onset_activations, dtype=np.float32)
        if onset_activations is not None
        else None
    )
    cqt_array = (
        np.asarray(fundamental_energy, dtype=np.float32)
        if fundamental_energy is not None
        else None
    )
    for name, array in (
        ("note_activations", note_array),
        ("onset_activations", onset_array),
        ("fundamental_energy", cqt_array),
    ):
        if array is not None and (array.ndim != 2 or array.shape[1] != MIDI_PITCH_COUNT):
            raise ValueError(f"{name} must be [frames, {MIDI_PITCH_COUNT}]")
        if array is not None and len(times) != array.shape[0]:
            raise ValueError(f"{name} frame count does not match pitch_times")

    rows: list[dict[str, Any]] = []
    for note in reference:
        start = float(note.start)
        note_end = min(float(note.end), start + note_window_s)
        onset_start = max(0.0, start - onset_window_s)
        onset_end = start + onset_window_s
        local = _local_audio_energy(
            sample_array, sample_rate, start, note_end, track_rms_db
        )
        column = int(note.pitch) - MIDI_LOW
        row: dict[str, Any] = {
            "audio": local,
            "pitch_frame_column": column if 0 <= column < MIDI_PITCH_COUNT else None,
            "note_window": [round(start, 6), round(note_end, 6)],
            "onset_window": [round(onset_start, 6), round(onset_end, 6)],
            "note_activation_window_status": "unavailable_no_evidence",
            "note_activation_window_frames": 0,
            "note_activation_active_frames": None,
            "note_activation_window_fallback_nearest": False,
            "note_activation_window_fallback": None,
            "note_activation_threshold_status": "unavailable",
            "note_activation_reaches_frame_threshold": None,
            "onset_activation_window_status": "unavailable_no_evidence",
            "onset_activation_window_frames": 0,
            "onset_activation_window_fallback_nearest": False,
            "onset_activation_window_fallback": None,
            "onset_activation_threshold_status": "unavailable",
            "onset_activation_reaches_onset_threshold": None,
            "cqt_fundamental_window_status": "unavailable_no_evidence",
            "cqt_window_frames": 0,
            "cqt_window_fallback_nearest": False,
            "cqt_fundamental_window_fallback": None,
        }
        if 0 <= column < MIDI_PITCH_COUNT and not len(times):
            row["note_activation_window_status"] = "unavailable_no_pitch_frames"
            row["onset_activation_window_status"] = "unavailable_no_pitch_frames"
            row["cqt_fundamental_window_status"] = "unavailable_no_pitch_frames"
        if 0 <= column < MIDI_PITCH_COUNT and len(times):
            if note_array is not None:
                selected, fallback = _window_values(
                    times, note_array[:, column], start, note_end
                )
                row["note_activation_window_fallback_nearest"] = bool(fallback)
                if fallback:
                    row["note_activation_window_status"] = (
                        "fallback_outside_window"
                        if len(selected)
                        else "unavailable_no_pitch_frames"
                    )
                    row["note_activation_peak"] = None
                    row["note_activation_mean"] = None
                    if len(selected):
                        row["note_activation_window_fallback"] = (
                            _window_fallback_diagnostic(
                                times, note_array[:, column], start, note_end
                            )
                        )
                else:
                    row["note_activation_window_status"] = "valid_window"
                    row["note_activation_threshold_status"] = "available"
                    row["note_activation_peak"] = _round(
                        float(np.max(selected)), 6
                    )
                    row["note_activation_mean"] = _round(
                        float(np.mean(selected)), 6
                    )
                    row["note_activation_active_frames"] = int(
                        np.count_nonzero(selected >= float(frame_threshold))
                    )
                    row["note_activation_window_frames"] = int(len(selected))
            if onset_array is not None:
                selected, fallback = _window_values(
                    times, onset_array[:, column], onset_start, onset_end
                )
                row["onset_activation_window_fallback_nearest"] = bool(fallback)
                if fallback:
                    row["onset_activation_window_status"] = (
                        "fallback_outside_window"
                        if len(selected)
                        else "unavailable_no_pitch_frames"
                    )
                    row["onset_activation_peak"] = None
                    if len(selected):
                        row["onset_activation_window_fallback"] = (
                            _window_fallback_diagnostic(
                                times,
                                onset_array[:, column],
                                onset_start,
                                onset_end,
                            )
                        )
                else:
                    row["onset_activation_window_status"] = "valid_window"
                    row["onset_activation_threshold_status"] = "available"
                    row["onset_activation_peak"] = _round(
                        float(np.max(selected)), 6
                    )
                    row["onset_activation_window_frames"] = int(len(selected))
            if cqt_array is not None:
                selected, fallback = _window_values(
                    times, cqt_array[:, column], start, note_end
                )
                row["cqt_window_fallback_nearest"] = bool(fallback)
                if fallback:
                    row["cqt_fundamental_window_status"] = (
                        "fallback_outside_window"
                        if len(selected)
                        else "unavailable_no_pitch_frames"
                    )
                    row["cqt_fundamental_peak"] = None
                    row["cqt_fundamental_mean"] = None
                    if len(selected):
                        row["cqt_fundamental_window_fallback"] = (
                            _window_fallback_diagnostic(
                                times, cqt_array[:, column], start, note_end
                            )
                        )
                else:
                    row["cqt_fundamental_window_status"] = "valid_window"
                    row["cqt_fundamental_peak"] = _round(
                        float(np.max(selected)), 8
                    )
                    row["cqt_fundamental_mean"] = _round(
                        float(np.mean(selected)), 8
                    )
                    row["cqt_window_frames"] = int(len(selected))
        if row["note_activation_window_status"] == "valid_window":
            active = int(row.get("note_activation_active_frames") or 0)
            row["note_activation_reaches_frame_threshold"] = active > 0
        if row["onset_activation_window_status"] == "valid_window":
            row["onset_activation_reaches_onset_threshold"] = (
                float(row["onset_activation_peak"]) >= float(onset_threshold)
            )
        rows.append(row)
    return rows


def _evidence_distribution(
    row_list: Sequence[dict[str, Any]], key_path: Sequence[str]
) -> list[float]:
    values: list[float] = []
    for row in row_list:
        value: Any = row
        for key in key_path:
            value = value.get(key) if isinstance(value, dict) else None
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            values.append(float(value))
    return values


def _evidence_group_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "audio_rms_dbfs": _summarize_values(
            _evidence_distribution(rows, ("audio", "rms_dbfs"))
        ),
        "audio_rms_relative_to_track_db": _summarize_values(
            _evidence_distribution(
                rows, ("audio", "rms_relative_to_track_db")
            )
        ),
        "cqt_fundamental_peak": _summarize_values(
            _evidence_distribution(rows, ("cqt_fundamental_peak",))
        ),
        "cqt_fundamental_mean": _summarize_values(
            _evidence_distribution(rows, ("cqt_fundamental_mean",))
        ),
        "note_activation_peak": _summarize_values(
            _evidence_distribution(rows, ("note_activation_peak",))
        ),
        "note_activation_mean": _summarize_values(
            _evidence_distribution(rows, ("note_activation_mean",))
        ),
        "onset_activation_peak": _summarize_values(
            _evidence_distribution(rows, ("onset_activation_peak",))
        ),
        "note_activation_frames_ge_frame_threshold": _summarize_values(
            _evidence_distribution(rows, ("note_activation_active_frames",))
        ),
    }


def _window_state_counts(rows: Sequence[dict[str, Any]], prefix: str) -> dict[str, int]:
    valid = sum(
        1 for row in rows if row.get(f"{prefix}_window_status") == "valid_window"
    )
    fallback = sum(
        1
        for row in rows
        if row.get(f"{prefix}_window_status") == "fallback_outside_window"
    )
    return {
        "reference_notes": len(rows),
        "valid_window": valid,
        "fallback_outside_window": fallback,
        "unavailable": len(rows) - valid - fallback,
    }


def _evidence_bin_table(
    outcomes: Sequence[dict[str, Any]],
    evidence_rows: Sequence[dict[str, Any]],
    definition: Sequence[tuple[str, Callable[[float], bool]]],
    getter: Callable[[dict[str, Any]], float | None],
) -> list[dict[str, Any]]:
    labels = [label for label, _predicate in definition]
    buckets = {
        label: {"label": label, "reference_notes": 0, "matched": 0, "missed": 0}
        for label in labels
    }
    for outcome, evidence in zip(outcomes, evidence_rows):
        value = getter(evidence)
        if value is None or not math.isfinite(float(value)):
            continue
        label = next(
            (name for name, predicate in definition if predicate(float(value))),
            labels[-1],
        )
        row = buckets[label]
        row["reference_notes"] += 1
        row["matched" if outcome["status"] == "matched" else "missed"] += 1
    return [_finish_bucket(buckets[label]) for label in labels]


def summarize_note_evidence(
    outcomes: Sequence[dict[str, Any]],
    evidence_rows: Sequence[dict[str, Any]],
    *,
    frame_threshold: float,
    onset_threshold: float,
) -> dict[str, Any]:
    if len(outcomes) != len(evidence_rows):
        raise ValueError("evidence rows must align with reference outcomes")
    matched_rows = [
        row for row, outcome in zip(evidence_rows, outcomes) if outcome["status"] == "matched"
    ]
    missed_rows = [
        row for row, outcome in zip(evidence_rows, outcomes) if outcome["status"] == "missed"
    ]
    energy_bins = [
        ("<= -10 dB", lambda value: value <= -10.0),
        ("-10 to -6 dB", lambda value: value <= -6.0),
        ("-6 to -3 dB", lambda value: value <= -3.0),
        ("-3 to 0 dB", lambda value: value <= 0.0),
        ("0 to 3 dB", lambda value: value <= 3.0),
        ("3 to 6 dB", lambda value: value <= 6.0),
        ("> 6 dB", lambda value: True),
    ]
    activation_bins = [
        ("<0.10", lambda value: value < 0.10),
        ("0.10-0.30", lambda value: value < 0.30),
        ("0.30-0.50", lambda value: value < 0.50),
        ("0.50-0.70", lambda value: value < 0.70),
        (">=0.70", lambda value: True),
    ]
    summary = {
        "frame_threshold": float(frame_threshold),
        "onset_threshold": float(onset_threshold),
        "matched": _evidence_group_summary(matched_rows),
        "missed": _evidence_group_summary(missed_rows),
        "evidence_window_counts": {
            prefix: {
                "all": _window_state_counts(evidence_rows, prefix),
                "matched": _window_state_counts(matched_rows, prefix),
                "missed": _window_state_counts(missed_rows, prefix),
            }
            for prefix in (
                "note_activation",
                "onset_activation",
                "cqt_fundamental",
            )
        },
        "missed_activation_flags": {
            "no_note_frame_at_or_above_frame_threshold": sum(
                1
                for row in missed_rows
                if row.get("note_activation_reaches_frame_threshold") is False
            ),
            "note_activation_peak_at_or_above_frame_threshold": sum(
                1
                for row in missed_rows
                if row.get("note_activation_reaches_frame_threshold") is True
            ),
            "note_activation_threshold_unavailable": sum(
                1
                for row in missed_rows
                if row.get("note_activation_threshold_status") == "unavailable"
            ),
            "note_activation_window_fallback_excluded_from_threshold": sum(
                1
                for row in missed_rows
                if row.get("note_activation_window_status")
                == "fallback_outside_window"
            ),
            "onset_activation_peak_below_onset_threshold": sum(
                1
                for row in missed_rows
                if row.get("onset_activation_peak") is not None
                and float(row["onset_activation_peak"]) < float(onset_threshold)
            ),
            "onset_activation_threshold_unavailable": sum(
                1
                for row in missed_rows
                if row.get("onset_activation_threshold_status") == "unavailable"
            ),
            "onset_activation_window_fallback_excluded_from_threshold": sum(
                1
                for row in missed_rows
                if row.get("onset_activation_window_status")
                == "fallback_outside_window"
            ),
        },
        "strata": {
            "local_energy_relative_to_track_db": _evidence_bin_table(
                outcomes,
                evidence_rows,
                energy_bins,
                lambda row: (
                    float(row["audio"]["rms_relative_to_track_db"])
                    if row.get("audio", {}).get("rms_relative_to_track_db")
                    is not None
                    else None
                ),
            ),
            "note_activation_peak": _evidence_bin_table(
                outcomes,
                evidence_rows,
                activation_bins,
                lambda row: (
                    float(row["note_activation_peak"])
                    if row.get("note_activation_peak") is not None
                    else None
                ),
            ),
            "onset_activation_peak": _evidence_bin_table(
                outcomes,
                evidence_rows,
                activation_bins,
                lambda row: (
                    float(row["onset_activation_peak"])
                    if row.get("onset_activation_peak") is not None
                    else None
                ),
            ),
            "cqt_fundamental_peak": _evidence_bin_table(
                outcomes,
                evidence_rows,
                [
                    ("<0.10", lambda value: value < 0.10),
                    ("0.10-0.30", lambda value: value < 0.30),
                    ("0.30-0.60", lambda value: value < 0.60),
                    ("0.60-1.00", lambda value: value < 1.00),
                    ("1.00-2.00", lambda value: value < 2.00),
                    (">=2.00", lambda value: True),
                ],
                lambda row: (
                    float(row["cqt_fundamental_peak"])
                    if row.get("cqt_fundamental_peak") is not None
                    else None
                ),
            ),
        },
    }
    return summary


def _aggregate_outcomes(fixtures: Sequence[dict[str, Any]]) -> dict[str, Any]:
    totals: Counter[str] = Counter()
    for fixture in fixtures:
        diag = fixture["recall_diagnostics"]
        for key in (
            "reference_notes",
            "estimated_notes",
            "matched_notes",
            "missed_reference_notes",
            "extra_estimated_notes",
        ):
            totals[key] += int(diag["summary"][key])
    return dict(totals)


def _evidence_support_summary(
    all_outcomes: Sequence[dict[str, Any]],
    onset_threshold: float,
) -> dict[str, int]:
    missed = [item for item in all_outcomes if item["status"] == "missed"]

    def flag(item: dict[str, Any], key: str) -> bool | None:
        evidence = item.get("evidence") or {}
        value = evidence.get(key)
        if value is True:
            return True
        if value is False:
            return False
        return None

    def field(item: dict[str, Any], key: str) -> Any:
        return (item.get("evidence") or {}).get(key)

    return {
        "missed_with_decoded_candidate": sum(
            1
            for item in missed
            if item.get("decoded_candidate_outcome")
            == "decoded_candidate_not_matched_in_raw_output"
        ),
        "missed_without_decoded_candidate": sum(
            1
            for item in missed
            if item.get("decoded_candidate_outcome") == "no_decoded_candidate"
        ),
        "missed_with_note_activation_threshold_unavailable": sum(
            1
            for item in missed
            if field(item, "note_activation_threshold_status") == "unavailable"
        ),
        "missed_with_note_activation_window_fallback_excluded_from_threshold": sum(
            1
            for item in missed
            if field(item, "note_activation_window_status")
            == "fallback_outside_window"
        ),
        "missed_with_onset_activation_threshold_unavailable": sum(
            1
            for item in missed
            if field(item, "onset_activation_threshold_status") == "unavailable"
        ),
        "missed_with_onset_activation_window_fallback_excluded_from_threshold": sum(
            1
            for item in missed
            if field(item, "onset_activation_window_status")
            == "fallback_outside_window"
        ),
        "missed_without_decoded_candidate_and_no_frame_activation_ge_threshold": sum(
            1
            for item in missed
            if item.get("decoded_candidate_outcome") == "no_decoded_candidate"
            and flag(item, "note_activation_reaches_frame_threshold") is False
        ),
        "missed_without_decoded_candidate_but_frame_activation_ge_threshold": sum(
            1
            for item in missed
            if item.get("decoded_candidate_outcome") == "no_decoded_candidate"
            and flag(item, "note_activation_reaches_frame_threshold") is True
        ),
        "missed_with_note_activation_peak_ge_frame_threshold": sum(
            1
            for item in missed
            if flag(item, "note_activation_reaches_frame_threshold") is True
        ),
        "missed_with_onset_activation_peak_below_onset_threshold": sum(
            1
            for item in missed
            if field(item, "onset_activation_peak") is not None
            and float(field(item, "onset_activation_peak")) < float(onset_threshold)
        ),
        "missed_with_pitch_mismatch_hypothesis": sum(
            1
            for item in missed
            if item.get("detection_hypothesis")
            and item["detection_hypothesis"]["kind"] == "pitch_mismatch_candidate"
        ),
        "missed_with_onset_deviation_hypothesis": sum(
            1
            for item in missed
            if item.get("detection_hypothesis")
            and item["detection_hypothesis"]["kind"] == "onset_deviation_candidate"
        ),
        "missed_without_any_hypothesis": sum(
            1 for item in missed if item.get("detection_hypothesis") is None
        ),
    }


def _attach_decoded_candidate_trace(
    diagnosis: dict[str, Any],
    trace: dict[str, Any],
) -> None:
    """Link missed reference outcomes to their one-to-one candidate trace."""

    by_index = {
        int(item["candidate_index"]): item for item in trace.get("candidates", [])
    }
    missed_trace: list[dict[str, Any]] = []
    reached_onset_errors: list[float] = []
    reached_onset_abs_errors: list[float] = []
    reached_outside_tolerance = 0
    linked = 0
    for outcome in diagnosis.get("reference_notes", []):
        if outcome.get("status") != "missed":
            continue
        decoded_item = outcome.get("basic_pitch_decoded_candidate")
        if not isinstance(decoded_item, dict):
            continue
        candidate_index = decoded_item.get("decoded_candidate_index")
        trace_item = by_index.get(int(candidate_index)) if candidate_index is not None else None
        if trace_item is None:
            continue
        linked += 1
        missed_trace.append(trace_item)
        trace_summary = {
            "candidate_index": int(trace_item["candidate_index"]),
            "status": trace_item["status"],
            "loss_stage": trace_item["loss_stage"],
            "last_stage_present": trace_item["last_stage_present"],
            "disposition": trace_item["disposition"],
            "related_candidate_index": trace_item["related_candidate_index"],
            "result_notes_index": trace_item["result_notes_index"],
            "unknown": bool(trace_item["unknown"]),
        }
        if trace_item["status"] == "reached_result_notes":
            result_note = trace_item["result_note"]
            onset_error_ms = (
                float(result_note["start_s"]) - float(outcome["start_s"])
            ) * 1000.0
            reached_onset_errors.append(onset_error_ms)
            reached_onset_abs_errors.append(abs(onset_error_ms))
            trace_summary["result_note"] = result_note
            trace_summary["result_onset_error_ms"] = _round(onset_error_ms, 3)
            trace_summary["result_onset_abs_error_ms"] = _round(
                abs(onset_error_ms), 3
            )
            trace_summary["within_official_onset_tolerance"] = (
                abs(onset_error_ms) <= DEFAULT_THRESHOLDS.onset_tolerance_s * 1000.0
            )
            if not trace_summary["within_official_onset_tolerance"]:
                reached_outside_tolerance += 1
        outcome["decoded_candidate_trace"] = trace_summary
    trace["missed_reference_candidate_summary"] = {
        "count": linked,
        "reached_result_notes_but_unmatched": sum(
            1
            for item in missed_trace
            if item["status"] == "reached_result_notes"
        ),
        "reached_result_notes_onset_outside_official_tolerance": reached_outside_tolerance,
        "reached_result_notes_onset_signed_error_ms": _summarize_values(
            reached_onset_errors
        ),
        "reached_result_notes_onset_abs_error_ms": _summarize_values(
            reached_onset_abs_errors
        ),
        "lost_before_result_notes": sum(
            1
            for item in missed_trace
            if item["status"] == "lost_before_result_notes"
        ),
        "unknown_candidates": sum(
            1 for item in missed_trace if item.get("unknown") is True
        ),
        "by_loss_stage": dict(
            sorted(
                Counter(
                    item["loss_stage"]
                    for item in missed_trace
                    if item["status"] == "lost_before_result_notes"
                ).items()
            )
        ),
        "by_disposition": dict(
            sorted(Counter(item["disposition"] for item in missed_trace).items())
        ),
    }
    diagnosis["decoded_candidate_trace"] = trace


def _aggregate_candidate_trace_summary(
    fixtures: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    totals: Counter[str] = Counter()
    loss_stages: Counter[str] = Counter()
    dispositions: Counter[str] = Counter()
    missed_loss_stages: Counter[str] = Counter()
    missed_dispositions: Counter[str] = Counter()
    missed_totals: Counter[str] = Counter()
    reached_onset_errors: list[float] = []
    reached_onset_abs_errors: list[float] = []
    stage_totals: dict[str, dict[str, int]] = {}
    for fixture in fixtures:
        trace = fixture["recall_diagnostics"].get("decoded_candidate_trace")
        if not trace:
            continue
        summary = trace["summary"]
        for key in (
            "total_candidates",
            "reached_result_notes",
            "lost_before_result_notes",
            "unknown_candidates",
        ):
            totals[key] += int(summary.get(key, 0))
        loss_stages.update(summary.get("by_loss_stage", {}))
        dispositions.update(summary.get("by_disposition", {}))
        missed = trace.get("missed_reference_candidate_summary", {})
        for key in (
            "count",
            "reached_result_notes_but_unmatched",
            "reached_result_notes_onset_outside_official_tolerance",
            "lost_before_result_notes",
            "unknown_candidates",
        ):
            missed_totals[key] += int(missed.get(key, 0))
        missed_loss_stages.update(missed.get("by_loss_stage", {}))
        missed_dispositions.update(missed.get("by_disposition", {}))
        for outcome in fixture["recall_diagnostics"].get("reference_notes", []):
            linked_trace = outcome.get("decoded_candidate_trace") or {}
            if linked_trace.get("status") == "reached_result_notes":
                signed = float(linked_trace["result_onset_error_ms"])
                reached_onset_errors.append(signed)
                reached_onset_abs_errors.append(abs(signed))
        for stage_row in trace.get("stage_counts", []):
            bucket = stage_totals.setdefault(
                str(stage_row["stage"]),
                {"input_notes": 0, "output_notes": 0, "lost_candidates": 0},
            )
            if stage_row.get("input_notes") is not None:
                bucket["input_notes"] += int(stage_row["input_notes"])
            bucket["output_notes"] += int(stage_row["output_notes"])
            bucket["lost_candidates"] += len(
                stage_row.get("lost_candidate_indices", [])
            )
    stage_order = (
        fixtures[0]["recall_diagnostics"]["decoded_candidate_trace"]["stage_order"]
        if fixtures
        and fixtures[0]["recall_diagnostics"].get("decoded_candidate_trace")
        else []
    )
    return {
        "all_decoded_candidates": {
            **dict(totals),
            "by_loss_stage": dict(sorted(loss_stages.items())),
            "by_disposition": dict(sorted(dispositions.items())),
        },
        "missed_reference_decoded_candidates": {
            **dict(missed_totals),
            "by_loss_stage": dict(sorted(missed_loss_stages.items())),
            "by_disposition": dict(sorted(missed_dispositions.items())),
            "reached_result_notes_onset_signed_error_ms": _summarize_values(
                reached_onset_errors
            ),
            "reached_result_notes_onset_abs_error_ms": _summarize_values(
                reached_onset_abs_errors
            ),
        },
        "stage_flow": [
            {"stage": stage, **stage_totals.get(stage, {})}
            for stage in stage_order
        ],
    }


def _evidence_group_breakdown(
    all_outcomes: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {
        "decoded_candidate_unmatched_in_raw_output": {},
        "no_decoded_candidate_window_unavailable": {},
        "no_decoded_candidate_no_frame_activation": {},
        "no_decoded_candidate_but_frame_activation": {},
    }
    for item in all_outcomes:
        if item["status"] != "missed":
            continue
        if (
            item.get("decoded_candidate_outcome")
            == "decoded_candidate_not_matched_in_raw_output"
        ):
            group = "decoded_candidate_unmatched_in_raw_output"
        elif (
            item.get("decoded_candidate_outcome") == "no_decoded_candidate"
            and (item.get("evidence") or {}).get(
                "note_activation_threshold_status"
            )
            == "unavailable"
        ):
            group = "no_decoded_candidate_window_unavailable"
        elif (
            item.get("decoded_candidate_outcome") == "no_decoded_candidate"
            and (item.get("evidence") or {}).get(
                "note_activation_reaches_frame_threshold"
            )
            is False
        ):
            group = "no_decoded_candidate_no_frame_activation"
        else:
            group = "no_decoded_candidate_but_frame_activation"
        row = groups[group]
        row["count"] = int(row.get("count", 0)) + 1
        primary = item["miss_primary_category"]
        row[primary] = int(row.get(primary, 0)) + 1
        # Keep a compact overlap view too (tags overlap by construction).
        for tag in item["miss_categories"]:
            row[f"tag:{tag}"] = int(row.get(f"tag:{tag}", 0)) + 1
    return groups


def _macro_metric_means(
    fixtures: Sequence[dict[str, Any]],
) -> dict[str, dict[str, float | None]]:
    modes = ("off", "light", "medium")
    result: dict[str, dict[str, float | None]] = {}
    for mode in modes:
        values: dict[str, list[float]] = {}
        for fixture in fixtures:
            metrics = fixture["official_metrics_by_mode"][mode]
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    values.setdefault(key, []).append(float(value))
        result[mode] = {
            key: (_round(float(np.mean(items)), 5) if items else None)
            for key, items in values.items()
        }
    return result


def _compare_committed_baseline(
    fixtures: Sequence[dict[str, Any]],
    aggregate: dict[str, Any],
    baseline_path: str | Path | None,
) -> dict[str, Any] | None:
    if baseline_path is None:
        return None
    path = Path(baseline_path)
    if not path.is_file():
        return None
    baseline = json.loads(path.read_text(encoding="utf-8"))
    baseline_summary = baseline.get("summary", {}).get("mode_metrics", {})
    fresh = aggregate.get("official_metrics_by_mode_macro_mean", {})
    comparisons: dict[str, Any] = {}
    max_difference = 0.0
    all_match = True
    for mode in ("off", "light", "medium"):
        mode_result: dict[str, Any] = {}
        for key, value in baseline_summary.get(mode, {}).items():
            expected = value.get("mean") if isinstance(value, dict) else None
            actual = fresh.get(mode, {}).get(key)
            if expected is None or actual is None:
                continue
            difference = abs(float(actual) - float(expected))
            max_difference = max(max_difference, difference)
            mode_result[key] = {
                "committed_mean": expected,
                "fresh_mean": actual,
                "abs_difference": _round(difference, 8),
            }
            if difference > 1e-5:
                all_match = False
        comparisons[mode] = mode_result
    per_fixture: dict[str, Any] = {}
    for fixture in fixtures:
        name = fixture["name"]
        committed = next(
            (
                item
                for item in baseline.get("fixtures", [])
                if item.get("name") == name
            ),
            None,
        )
        if committed is None:
            per_fixture[name] = {"matched": False}
            continue
        diffs: list[float] = []
        for mode in ("off", "light", "medium"):
            for key in ("note_precision", "note_recall", "note_f1"):
                expected = committed["metrics_by_mode"][mode][key]
                actual = fixture["official_metrics_by_mode"][mode][key]
                diffs.append(abs(float(actual) - float(expected)))
        maximum = max(diffs, default=0.0)
        per_fixture[name] = {
            "matches_committed": maximum <= 1e-9,
            "max_abs_difference": _round(maximum, 8),
        }
    all_per_fixture_match = all(
        item.get("matches_committed") is True for item in per_fixture.values()
    )
    all_match = bool(all_match and all_per_fixture_match)
    project_root = Path(__file__).resolve().parent.parent
    try:
        display_baseline_path = path.resolve().relative_to(project_root).as_posix()
    except ValueError:
        display_baseline_path = str(path).replace("\\", "/")
    return {
        "baseline_path": display_baseline_path,
        "source": "docs/benchmarks/piano_real_results.json (real group only)",
        "mode_macro_mean": comparisons,
        "per_fixture": per_fixture,
        "max_abs_difference_mode_means": _round(max_difference, 8),
        "matches_committed_baseline": all_match,
    }


def _aggregate_strata_for_report(
    all_outcomes: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    return _build_strata(all_outcomes)


def run_piano_recall_diagnostics(
    output_dir: str | Path,
    *,
    config: Any | None = None,
    fixture_names: Iterable[str] | None = None,
    fixture_root: str | Path | None = None,
    progress: Callable[[int, int, str, str], None] | None = None,
    baseline_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the real-piano fixtures and write JSON + Markdown diagnostics."""

    from . import __version__
    from .ab_compare import compute_cleanup_variants
    from .audio_loader import load_audio
    from .config import TranscriptionConfig
    from .note_detection import decode_note_events
    from .piano_suite import (
        PIANO_ATTRIBUTION_REAL,
        PIANO_LICENSE_REAL,
        available_real_piano_fixtures,
        load_real_piano_fixture,
    )
    from .pipeline import run_pipeline
    from .preprocessing import ANALYSIS_SAMPLE_RATE, preprocess_audio

    cfg = config or TranscriptionConfig()
    if not isinstance(cfg, TranscriptionConfig):
        raise TypeError("config must be a TranscriptionConfig")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    available = available_real_piano_fixtures(fixture_root)
    requested = list(fixture_names) if fixture_names is not None else list(available)
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise ValueError(
            f"Unknown or unavailable real piano fixture(s): {unknown}; "
            f"available/valid names: {available}"
        )
    if not requested:
        raise ValueError(
            "No real piano fixtures available; see benchmark_data/piano/real/README.md"
        )

    fixtures: list[dict[str, Any]] = []
    all_outcomes: list[dict[str, Any]] = []
    all_evidence_rows: list[dict[str, Any]] = []
    all_reference: list[NoteEvent] = []
    for index, name in enumerate(requested):
        if progress is not None:
            progress(index, len(requested), name, "start")
        fixture = load_real_piano_fixture(name, fixture_root)
        run_dir = output / "runs" / name
        result = run_pipeline(fixture.audio_path, config=cfg, output_dir=run_dir)
        evidence = result.cleanup_evidence or {}
        if (
            evidence.get("pitch_note_activations") is None
            or evidence.get("pitch_onset_activations") is None
            or evidence.get("energy_times") is None
            or evidence.get("decoded_notes") is None
            or evidence.get("candidate_trace_stages") is None
        ):
            raise RuntimeError(
                "pipeline did not retain activation or candidate-trace evidence"
            )
        replayed_decoded = decode_note_events(
            evidence["pitch_note_activations"],
            evidence["pitch_onset_activations"],
            evidence["energy_times"],
            frame_threshold=cfg.frame_threshold,
            onset_threshold=cfg.onset_threshold,
            min_note_duration_s=cfg.min_note_duration_s,
            source=result.pitch_backend,
            allow_frame_only_notes=cfg.allow_frame_only_notes,
        )
        decoded = list(evidence["decoded_notes"])
        if len(replayed_decoded) != len(decoded) or any(
            replayed.to_dict() != actual.to_dict()
            for replayed, actual in zip(replayed_decoded, decoded)
        ):
            raise RuntimeError(
                "decode_note_events replay did not reproduce the pipeline candidates"
            )
        diagnosis = diagnose_note_recall(
            fixture.notes,
            result.notes,
            decoded_notes=decoded,
        )
        diagnosis["decoded_candidate_replay"] = {
            "replayed_decoded_candidates": len(replayed_decoded),
            "pipeline_diagnostics_decoded_notes": int(
                result.diagnostics.get("pitch", {}).get("decoded_notes", -1)
            ),
            "pipeline_retained_decoded_candidates": len(decoded),
            "count_matches_pipeline_diagnostics": len(replayed_decoded)
            == int(result.diagnostics.get("pitch", {}).get("decoded_notes", -1)),
            "replay_matches_pipeline_candidates_one_to_one": True,
        }
        _attach_decoded_candidate_trace(
            diagnosis,
            trace_decoded_candidate_stages(
                decoded,
                evidence["candidate_trace_stages"],
                result.notes,
            ),
        )

        audio = load_audio(
            fixture.audio_path,
            target_sample_rate=ANALYSIS_SAMPLE_RATE,
            mono=True,
            max_seconds=cfg.max_audio_seconds,
        )
        pre = preprocess_audio(
            audio,
            target_sample_rate=ANALYSIS_SAMPLE_RATE,
            highpass_hz=30.0,
            normalize_peak=0.95,
            max_seconds=cfg.max_audio_seconds,
        )
        evidence_rows = compute_note_evidence(
            fixture.notes,
            samples=pre.samples,
            sample_rate=pre.sample_rate,
            pitch_times=evidence["energy_times"],
            note_activations=evidence["pitch_note_activations"],
            onset_activations=evidence["pitch_onset_activations"],
            fundamental_energy=evidence.get("fundamental_energy"),
            frame_threshold=cfg.frame_threshold,
            onset_threshold=cfg.onset_threshold,
        )
        diagnosis["evidence_analysis"] = summarize_note_evidence(
            diagnosis["reference_notes"],
            evidence_rows,
            frame_threshold=cfg.frame_threshold,
            onset_threshold=cfg.onset_threshold,
        )
        for outcome, evidence_row in zip(
            diagnosis["reference_notes"], evidence_rows
        ):
            if outcome["status"] == "missed":
                outcome["evidence"] = evidence_row

        estimated_beats = (
            [float(value) for value in result.beat_grid.beat_times]
            if result.beat_grid is not None
            else []
        )
        variants = compute_cleanup_variants(result)
        metrics_by_mode = {
            mode: round_metrics(
                evaluate_transcription(
                    fixture.notes,
                    variants[mode]["notes"],
                    reference_beats=[float(value) for value in fixture.beat_times],
                    estimated_beats=estimated_beats,
                )
            )
            for mode in ("off", "light", "medium")
        }
        fixtures.append(
            {
                "name": fixture.name,
                "title": fixture.title,
                "composer": fixture.composer,
                "maestro_split": fixture.maestro_split,
                "duration_s": round(fixture.duration_s, 6),
                "reference_note_count": len(fixture.notes),
                "raw_detected_note_count": len(result.notes),
                "audio_sha256": fixture.metadata.get("audio_sha256"),
                "midi_sha256": fixture.metadata.get("midi_sha256"),
                "official_metrics_by_mode": metrics_by_mode,
                "recall_diagnostics": diagnosis,
                "run_relative_dir": f"runs/{name}",
            }
        )
        all_outcomes.extend(diagnosis["reference_notes"])
        all_evidence_rows.extend(evidence_rows)
        all_reference.extend(fixture.notes)
        if progress is not None:
            progress(index, len(requested), name, "done")

    aggregate_counts = _aggregate_outcomes(fixtures)
    aggregate: dict[str, Any] = {
        "fixture_count": len(fixtures),
        **aggregate_counts,
        "official_metrics_by_mode_macro_mean": _macro_metric_means(fixtures),
        "miss_hypothesis_counts": {
            key: sum(
                int(fixture["recall_diagnostics"]["summary"]["miss_hypothesis_counts"][
                    key
                ])
                for fixture in fixtures
            )
            for key in (
                "pitch_mismatch_candidate",
                "onset_deviation_candidate",
                "no_candidate_hypothesis",
            )
        },
        "miss_multilabel_category_counts": {
            key: sum(
                int(
                    fixture["recall_diagnostics"]["summary"][
                        "miss_multilabel_category_counts"
                    ][key]
                )
                for fixture in fixtures
            )
            for key in PRIMARY_CATEGORIES
            if key != "other_unclassified"
        },
        "miss_primary_category_counts": {
            key: sum(
                int(
                    fixture["recall_diagnostics"]["summary"][
                        "miss_primary_category_counts"
                    ][key]
                )
                for fixture in fixtures
            )
            for key in PRIMARY_CATEGORIES
        },
        "pitch_region_reference_counts": dict(
            Counter(item["pitch_region"] for item in all_outcomes)
        ),
        "pitch_region_missed_counts": dict(
            Counter(
                item["pitch_region"]
                for item in all_outcomes
                if item["status"] == "missed"
            )
        ),
        "pair_error_summary": _summarize_pair_errors(all_outcomes),
        "strata": _aggregate_strata_for_report(all_outcomes),
        "evidence_analysis": summarize_note_evidence(
            all_outcomes,
            all_evidence_rows,
            frame_threshold=cfg.frame_threshold,
            onset_threshold=cfg.onset_threshold,
        ),
        "decoded_stage_counts": {
            "missed_with_decoded_candidate": sum(
                1
                for item in all_outcomes
                if item.get("decoded_candidate_outcome")
                == "decoded_candidate_not_matched_in_raw_output"
            ),
            "missed_without_decoded_candidate": sum(
                1
                for item in all_outcomes
                if item.get("decoded_candidate_outcome") == "no_decoded_candidate"
            ),
        },
        "decoded_candidate_trace_summary": _aggregate_candidate_trace_summary(
            fixtures
        ),
        "evidence_support_counts": _evidence_support_summary(
            all_outcomes, cfg.onset_threshold
        ),
        "evidence_group_breakdown": _evidence_group_breakdown(all_outcomes),
    }
    report: dict[str, Any] = {
        "report_type": "piano_recall_diagnostics",
        "created_at": utc_now_iso(),
        "engine_version": __version__,
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "data_kind": "real_piano_recordings",
        "license": PIANO_LICENSE_REAL,
        "attribution": PIANO_ATTRIBUTION_REAL,
        "warning": (
            "Real MAESTRO v3.0.0 audio with ASAP performance MIDI. The three "
            "bundled fixtures are regression fixtures, not an independent "
            "held-out split. Synthetic piano cases are not included or pooled."
        ),
        "scope": {
            "target": (
                "raw (off) notes before cleanup; light/medium metrics are "
                "reported only as unchanged regression context"
            ),
            "unchanged_components": [
                "Basic Pitch ONNX model and weights",
                "global confidence threshold",
                "onset detection and beat tracking",
                "CleanupMode formulas and defaults",
                "original MIDI and real datasets",
                "official note matching and precision/recall/F1 rules",
            ],
            "diagnostic_only": (
                "No recognition, cleanup or evaluation rule is tuned by this "
                "module; all extra links are descriptive hypotheses."
            ),
        },
        "config": cfg.to_dict(),
        "methodology": {
            "official_metric_definition": (
                "Note Precision/Recall/F1: exact MIDI pitch and absolute onset "
                "error <= 50 ms, one-to-one maximum matching; offsets are "
                "measured separately. Beat F1 uses +/-70 ms one-to-one matching."
            ),
            "matching": DEFAULT_THRESHOLDS.to_dict(),
            "classification": {
                "pitch_region": {
                    "bass": f"MIDI {MIDI_LOW}-{DEFAULT_THRESHOLDS.bass_max_pitch}",
                    "mid": (
                        f"MIDI {DEFAULT_THRESHOLDS.bass_max_pitch + 1}-"
                        f"{DEFAULT_THRESHOLDS.treble_min_pitch - 1}"
                    ),
                    "treble": (
                        f"MIDI {DEFAULT_THRESHOLDS.treble_min_pitch}-{MIDI_HIGH}"
                    ),
                },
                "weak_or_low_velocity": (
                    f"reference MIDI velocity <= {DEFAULT_THRESHOLDS.low_velocity_max}"
                ),
                "fast_ornament_or_short": (
                    "reference duration <= "
                    f"{DEFAULT_THRESHOLDS.short_note_max_duration_s:g} s or "
                    "note flag contains 'ornament'"
                ),
                "chord_inner_voice": (
                    "simultaneous reference onset cluster (anchor gap <= "
                    f"{DEFAULT_THRESHOLDS.chord_onset_cluster_s:g} s) has >= "
                    f"{DEFAULT_THRESHOLDS.chord_min_notes} notes and this "
                    "note is strictly between the cluster's lowest and highest pitch"
                ),
                "simultaneous_dense_polyphony": (
                    "reference note belongs to a simultaneous onset cluster "
                    f"of >= {DEFAULT_THRESHOLDS.dense_onset_min_notes} notes"
                ),
                "long_or_overlapping": (
                    f"reference duration >= {DEFAULT_THRESHOLDS.long_note_min_duration_s:g} s "
                    "or overlap with another reference note >= "
                    f"{DEFAULT_THRESHOLDS.overlap_min_duration_s:g} s"
                ),
                "other_unclassified": "no tag above (pitch region is an orthogonal dimension)",
                "primary_priority": list(PRIMARY_CATEGORIES),
                "note": (
                    "Multi-label counts may overlap. The primary category picks "
                    "the first matching tag in primary_priority; the primary "
                    "counts sum to the missed-note total."
                ),
            },
            "evidence_windows": {
                "local_audio_energy": (
                    "preprocessed 22050 Hz mono waveform; RMS and peak from "
                    "reference onset to min(reference end, onset + 0.15 s); "
                    "relative dB is minus whole-track RMS"
                ),
                "cqt_fundamental": (
                    "existing compute_cqt_pitch_energy grid at the reference "
                    "MIDI pitch, same note window; peak and mean"
                ),
                "basic_pitch_activation": (
                    "note activation peak/mean/count-frames >= frame threshold "
                    "only for frames sampled inside the note window; onset "
                    "activation peak in reference_onset +/- 0.05 s only for "
                    "sampled frames inside that window"
                ),
                "window_validity": (
                    "window boundaries are inclusive. With no sampled frame in "
                    "a window, the nearest frame is retained under "
                    "*_window_fallback for manual inspection only. It does not "
                    "enter peaks/means, threshold flags, strata or activation "
                    "conclusions; threshold_status is unavailable. Window status "
                    "is valid_window, fallback_outside_window or "
                    "unavailable_no_pitch_frames"
                ),
                "decoded_replay": (
                    "decode_note_events on the exact in-memory Basic Pitch "
                    "arrays with the run's unchanged config; replay count "
                    "must equal the pipeline's decoded_notes diagnostic"
                ),
                "candidate_stage_tracking": (
                    "one-to-one candidate-index trace through decode_note_events, "
                    "validation, onset snap, very-short filter, both same-pitch "
                    "cleanups, overtone filter, monophonic option and voice "
                    "assignment, ending at result.notes (raw/off). Cleanup "
                    "variants, quantization and MIDI export happen after that "
                    "endpoint and are never loss stages. A candidate that still "
                    "exists in result.notes but is not officially matched is "
                    "reported separately as reached_result_notes_but_unmatched. "
                    "If a loss branch cannot be resolved from the read-only "
                    "snapshot, its disposition stays unknown."
                ),
            },
        },
        "baseline_metrics": {
            "official_metrics_by_mode_macro_mean": _macro_metric_means(fixtures),
            "note": (
                "fresh run with the same default config; compare with "
                "docs/benchmarks/piano_real_results.json"
            ),
        },
        "fixtures": fixtures,
        "aggregate": aggregate,
        "limitations": [
            "Reference MIDI has a single channel (voice 0) for every note; it has no independent ground-truth voice labels. chord_position is a positional proxy inside simultaneous onset clusters.",
            "Category thresholds are explicit descriptive cut-offs, not causal claims or optimized settings.",
            "MIDI velocity is annotation velocity, not measured audio loudness; local RMS/activation/CQT are observational evidence and do not prove causality.",
            "MIDI note_off is key release; sustain-pedal ringing and duration differences are not separated by this diagnostic.",
            "Pitch-mismatch and onset-deviation links are candidate hypotheses between unused notes; they are not verified by listening and never change official matches.",
            "Nearest-frame fallback values are outside the requested evidence window and are retained only for manual diagnosis; they are not valid window-frame measurements and never determine activation-threshold state.",
            "Candidate-stage tracking is a read-only replay snapshot of fusion/voice assignment and ends at result.notes. It identifies the stage recorded by this implementation, not a causal judgment about why a rule fired; unresolved branches remain unknown.",
            "A candidate that reaches result.notes but is not officially matched reflects final onset/output matching (for example onset error above 50 ms), not deletion in fusion or voice assignment; the stage trace does not by itself prove what moved the onset.",
            "The three MAESTRO fixtures include train (1) and validation (2): they are regression fixtures, not an independent held-out test set.",
            "No per-note listening audit or manual score inspection was performed in this stage.",
        ],
        "hardware": hardware_snapshot(),
    }
    report["baseline_comparison"] = _compare_committed_baseline(
        fixtures, aggregate, baseline_path
    )
    write_json(output / "piano_recall_diagnostics.json", report)
    atomic_write_text(
        output / "piano_recall_diagnostics_report.md",
        render_piano_recall_diagnostics(report),
    )
    return report


def _format_number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(str(item) for item in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return lines


def _percent(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):.1f}%"


def _strata_rows(
    rows: Sequence[dict[str, Any]],
    labels: dict[str, str] | None = None,
) -> list[list[str]]:
    output: list[list[str]] = []
    for row in rows:
        label = row["label"]
        if labels and label in labels:
            label = f"{labels[label]} ({label})"
        output.append(
            [
                label,
                str(row["reference_notes"]),
                str(row["matched"]),
                str(row["missed"]),
                _percent(row.get("recall")),
            ]
        )
    return output


def _lowest_recall_bucket(
    rows: Sequence[dict[str, Any]], *, minimum_reference: int = 20
) -> dict[str, Any] | None:
    eligible = [
        row
        for row in rows
        if int(row["reference_notes"]) >= minimum_reference
        and row.get("recall") is not None
    ]
    if not eligible:
        return None
    return min(eligible, key=lambda row: float(row["recall"]))


def _find_bucket(
    rows: Sequence[dict[str, Any]], label: str
) -> dict[str, Any] | None:
    for row in rows:
        if row.get("label") == label:
            return row
    return None


def render_piano_recall_diagnostics(report: dict[str, Any]) -> str:
    """Render a human-readable Markdown report from the diagnostic JSON."""

    aggregate = report["aggregate"]
    fixtures = report["fixtures"]
    methodology = report.get("methodology", {})
    lines: list[str] = []
    lines.extend(
        [
            "# 第四阶段第一项：真实钢琴漏音诊断报告",
            "",
            f"- 报告类型：`{report.get('report_type')}`",
            f"- 生成时间：`{report.get('created_at')}`",
            f"- 引擎版本：`{report.get('engine_version')}`",
            f"- 诊断版本：`{report.get('diagnostic_version')}`",
            f"- 数据：{report.get('data_kind')}（真实钢琴数据，未与合成测试混算）",
            f"- 许可/署名：{report.get('license')} — {report.get('attribution')}",
            "",
            f"> {report.get('warning')}",
            "",
            "## 1. 结论摘要",
            "",
            (
                f"- 三段真实钢琴夹具共有 **{aggregate['reference_notes']}** 个标注音符，"
                f"原始（off）检出 **{aggregate['estimated_notes']}** 个；"
                f"一对一无误匹配 **{aggregate['matched_notes']}** 个、"
                f"漏检 **{aggregate['missed_reference_notes']}** 个、"
                f"多余检出 **{aggregate['extra_estimated_notes']}** 个。"
            ),
        ]
    )
    macro = aggregate["official_metrics_by_mode_macro_mean"]
    official = macro.get("off", {})
    lines.append(
        "- 官方指标（off 宏平均）："
        f"Precision **{_format_number(official.get('note_precision'), 5)}**、"
        f"Recall **{_format_number(official.get('note_recall'), 5)}**、"
        f"F1 **{_format_number(official.get('note_f1'), 5)}**。"
    )
    baseline_comparison = report.get("baseline_comparison")
    if baseline_comparison:
        matched_text = (
            "一致" if baseline_comparison.get("matches_committed_baseline") else "不一致"
        )
        lines.append(
            "- 与提交基线 `docs/benchmarks/piano_real_results.json` 的 real 组宏平均"
            f"**{matched_text}**（最大绝对差 "
            f"{_format_number(baseline_comparison.get('max_abs_difference_mode_means'), 8)}）。"
        )
    else:
        lines.append("- 未提供可用的已提交基线文件对比（只列出本次官方指标）。")

    lines.extend(
        [
            "",
            "### 夹具概览",
            "",
        ]
    )
    fixture_rows = []
    for fixture in fixtures:
        summary = fixture["recall_diagnostics"]["summary"]
        fixture_rows.append(
            [
                fixture["name"],
                fixture.get("maestro_split", ""),
                str(summary["reference_notes"]),
                str(summary["estimated_notes"]),
                str(summary["matched_notes"]),
                str(summary["missed_reference_notes"]),
                str(summary["extra_estimated_notes"]),
                _format_number(
                    fixture["official_metrics_by_mode"]["off"]["note_recall"], 3
                ),
            ]
        )
    lines.extend(
        _markdown_table(
            [
                "夹具",
                "MAESTRO split",
                "参考音符",
                "原始检出",
                "正确",
                "漏检",
                "多余",
                "off Recall",
            ],
            fixture_rows,
        )
    )
    lines.extend(["", "### 官方指标（三段真实钢琴宏平均，非微平均）", ""])
    mode_rows = []
    for mode in ("off", "light", "medium"):
        metrics = macro.get(mode, {})
        mode_rows.append(
            [
                mode,
                _format_number(metrics.get("note_precision"), 5),
                _format_number(metrics.get("note_recall"), 5),
                _format_number(metrics.get("note_f1"), 5),
                _format_number(metrics.get("onset_error_ms_mean"), 3),
                _format_number(metrics.get("offset_error_ms_mean"), 3),
                _format_number(metrics.get("beat_f1"), 5),
            ]
        )
    lines.extend(
        _markdown_table(
            [
                "模式",
                "Note Precision",
                "Note Recall",
                "Note F1",
                "onset 平均绝对误差 ms",
                "offset 平均绝对误差 ms",
                "Beat F1",
            ],
            mode_rows,
        )
    )
    lines.extend(
        [
            "",
            "说明：官方 Note 匹配规则保持不变（同 MIDI 音高、起音绝对误差 ≤50 ms，"
            "最大基数一对一指派）。诊断假设、分类和证据不参与上面任何指标的分子或分母。",
            "",
        ]
    )

    # Dynamic, data-derived summary bullets: only report measured associations.
    strata = aggregate["strata"]
    findings: list[str] = []
    missed_count = int(aggregate["missed_reference_notes"])
    duration_lowest = _lowest_recall_bucket(strata["duration"])
    if duration_lowest:
        findings.append(
            f"时值分层中召回最低的档位是 **{duration_lowest['label']}**"
            f"（{duration_lowest['matched']}/{duration_lowest['reference_notes']}，"
            f"{_percent(duration_lowest['recall'])}）"
        )
    short_count = int(
        aggregate["miss_multilabel_category_counts"].get(
            "fast_ornament_or_short", 0
        )
    )
    if short_count:
        findings.append(
            f"多标签中 **短音/快速装饰音** 命中 {short_count}/{missed_count}"
            f"（{_percent(short_count / max(1, missed_count))}）的漏检，是覆盖面最大的标签"
        )
    velocity_lowest = _lowest_recall_bucket(strata["velocity"])
    if velocity_lowest:
        findings.append(
            f"力度分层中召回最低的档位是 **{velocity_lowest['label']}**"
            f"（{velocity_lowest['matched']}/{velocity_lowest['reference_notes']}，"
            f"{_percent(velocity_lowest['recall'])}）；"
            "低力度很重要，但低力度标签只占漏检的一部分，不能单独解释全部漏检"
        )
    pitch_lowest = _lowest_recall_bucket(strata["pitch_region"])
    if pitch_lowest:
        findings.append(
            f"音区分层中召回最低的是 **{pitch_lowest['label']}**"
            f"（{_percent(pitch_lowest['recall'])}）"
        )
    chord_lowest = _lowest_recall_bucket(strata["chord_position"])
    if chord_lowest:
        findings.append(
            f"起音簇中的位置分层召回最低的是 **{chord_lowest['label']}**"
            f"（{_percent(chord_lowest['recall'])}）"
        )
    chord_rows = {row["label"]: row for row in strata["chord_position"]}
    if "inner" in chord_rows and "highest" in chord_rows:
        findings.append(
            "和弦内声部召回 "
            f"{_percent(chord_rows['inner']['recall'])}，低于最高声部的 "
            f"{_percent(chord_rows['highest']['recall'])}"
        )
    dense_six = _find_bucket(strata["onset_cluster_size"], "6+")
    solo_row = _find_bucket(strata["onset_cluster_size"], "1")
    if dense_six and solo_row:
        findings.append(
            f"同时起音簇 ≥6 音时召回降至 {_percent(dense_six['recall'])}"
            f"（单音层 {_percent(solo_row['recall'])}）"
        )
    energy_rows = aggregate["evidence_analysis"]["strata"][
        "local_energy_relative_to_track_db"
    ]
    energy_lowest = _lowest_recall_bucket(energy_rows)
    energy_highest = _find_bucket(energy_rows, "> 6 dB")
    if energy_lowest and energy_highest and energy_lowest["label"] != energy_highest["label"]:
        findings.append(
            "局部音频能量最低的召回档是 "
            f"**{energy_lowest['label']}**（{_percent(energy_lowest['recall'])}，"
            f"{energy_lowest['reference_notes']} 个参考）；但高能量档 "
            f"**> 6 dB** 的召回也只有 {_percent(energy_highest['recall'])}，"
            "因此音频能量不是唯一解释维度"
        )
    evidence_missed = aggregate["evidence_analysis"]["missed"]
    note_peak_missed = evidence_missed["note_activation_peak"]["median"]
    note_peak_matched = aggregate["evidence_analysis"]["matched"][
        "note_activation_peak"
    ]["median"]
    evidence_support = aggregate.get("evidence_support_counts", {})
    if evidence_support:
        findings.append(
            "Basic Pitch 音符激活峰值中位数：漏检 "
            f"**{_format_number(note_peak_missed, 4)}**，正确识别 "
            f"**{_format_number(note_peak_matched, 4)}**；"
            "无解码候选且有效音符窗口内无任何帧达到 frame 阈值的漏检有 "
            f"**{evidence_support.get('missed_without_decoded_candidate_and_no_frame_activation_ge_threshold', 0)}** 条，"
            "解码重放中存在候选但最终未匹配 raw 输出的有 "
            f"**{evidence_support.get('missed_with_decoded_candidate', 0)}** 条"
        )
    trace_summary = aggregate.get("decoded_candidate_trace_summary", {})
    if trace_summary:
        all_trace = trace_summary["all_decoded_candidates"]
        missed_trace = trace_summary["missed_reference_decoded_candidates"]
        findings.append(
            f"对全部 **{all_trace['total_candidates']}** 个解码候选按候选索引做一对一阶段追踪："
            f"**{all_trace['reached_result_notes']}** 个到达 `result.notes`，"
            f"**{all_trace['lost_before_result_notes']}** 个在到达前消失"
            f"（其中 cleanup 合并 {all_trace['by_loss_stage'].get('same_pitch_cleanup_1', 0) + all_trace['by_loss_stage'].get('same_pitch_cleanup_2', 0)}、"
            f"泛音过滤 {all_trace['by_loss_stage'].get('overtone_filtered', 0)}）；"
            "无候选丢在声部未分配阶段，未知归因 **"
            f"{all_trace['unknown_candidates']}** 条"
        )
        findings.append(
            f"上述 {missed_trace['count']} 条“有解码候选但漏检”并非全部解码后丢失："
            f"**{missed_trace['lost_before_result_notes']}** 条确实在 `result.notes` 前消失"
            f"（同音高清理合并 {missed_trace['by_loss_stage'].get('same_pitch_cleanup_1', 0) + missed_trace['by_loss_stage'].get('same_pitch_cleanup_2', 0)}、"
            f"泛音过滤 {missed_trace['by_loss_stage'].get('overtone_filtered', 0)}），"
            f"另有 **{missed_trace['reached_result_notes_but_unmatched']}** 条仍在 `result.notes` 中，"
            "只是最终起音偏差超出官方 50 ms 容差；这些不能记为融合/声部丢失"
        )
    if findings:
        lines.extend([f"- {item}。" for item in findings])
        lines.append("")

    lines.extend(
        [
            "## 2. 匹配与误差拆分",
            "",
            (
                f"总计：参考 {aggregate['reference_notes']}，检出 {aggregate['estimated_notes']}，"
                f"正确 {aggregate['matched_notes']}，漏检 {aggregate['missed_reference_notes']}，"
                f"多余 {aggregate['extra_estimated_notes']}。"
            ),
            "",
            "计数恒等式（每个夹具与总计都成立，并由测试锁定）：",
            "",
            "- `正确 + 漏检 = 参考音符数`",
            "- `正确 + 多余 = 检出音符数`",
            "- `多余检出声部（误检）` 只统计官方未匹配的估计音符；诊断假设不会把它们变成匹配。",
            "",
        ]
    )
    hypothesis_rows = []
    for fixture in fixtures:
        summary = fixture["recall_diagnostics"]["summary"]
        hypothesis_rows.append(
            [
                fixture["name"],
                str(summary["miss_hypothesis_counts"]["pitch_mismatch_candidate"]),
                str(summary["miss_hypothesis_counts"]["onset_deviation_candidate"]),
                str(summary["miss_hypothesis_counts"]["no_candidate_hypothesis"]),
                str(summary["missed_reference_notes"]),
            ]
        )
    lines.extend(
        _markdown_table(
            [
                "夹具",
                "音高错配候选",
                "起音偏差候选",
                "无候选",
                "漏检合计",
            ],
            hypothesis_rows,
        )
    )
    lines.extend(
        [
            "",
            "诊断假设的定义：",
            "",
            "- **音高错配候选**：一条尚未被官方匹配使用的估计音符，与漏检参考音符的起音差 ≤50 ms、"
            "音高不同且不超过 12 个半音；按起音差（再按音高差小者优先）一对一指派。",
            "- **起音偏差候选**：一条尚未使用的同音高估计音符，起音差 >50 ms 且 ≤250 ms；"
            "按起音差一对一指派。",
            "- 两类候选互斥、各自一对一；它们只是待核验假设，绝不能解释为 Recall 已提高。",
            "",
            "### 起音、时值和释放偏差（仅统计官方正确匹配）",
            "",
        ]
    )
    errors = aggregate["pair_error_summary"]
    error_rows = [
        [
            "起音绝对误差（均值 / 中位数 ms）",
            f"{_format_number(errors['onset_abs_error_ms']['mean'])} / {_format_number(errors['onset_abs_error_ms']['median'])}",
        ],
        [
            "起音有符号偏差（均值 / 中位数 ms；正=偏晚）",
            f"{_format_number(errors['onset_signed_error_ms']['mean'])} / {_format_number(errors['onset_signed_error_ms']['median'])}",
        ],
        [
            "时值绝对误差（均值 / 中位数 ms）",
            f"{_format_number(errors['duration_abs_error_ms']['mean'])} / {_format_number(errors['duration_abs_error_ms']['median'])}",
        ],
        [
            "释放时间绝对误差（均值 / 中位数 ms）",
            f"{_format_number(errors['release_offset_abs_error_ms']['mean'])} / {_format_number(errors['release_offset_abs_error_ms']['median'])}",
        ],
        [
            "时值误差 >50 / >100 ms 的匹配数",
            f"{errors['duration_error_over_50ms']} / {errors['duration_error_over_100ms']}",
        ],
        [
            "释放偏差 >50 / >100 ms 的匹配数",
            f"{errors['release_offset_over_50ms']} / {errors['release_offset_over_100ms']}",
        ],
        [
            "起音误差分布 0–10 / 10–25 / 25–50 ms",
            f"{errors['onset_abs_error_bins']['0-10 ms']} / {errors['onset_abs_error_bins']['>10-25 ms']} / {errors['onset_abs_error_bins']['>25-50 ms']}",
        ],
    ]
    lines.extend(_markdown_table(["误差项", "值"], error_rows))
    lines.extend(
        [
            "",
            "说明：官方匹配不要求时值一致，因此时值/释放偏差统计的是已正确匹配的音符，"
            "并不改变 Note Recall。释放误差会受延音踏板、MIDI note_off 语义和检测尾音影响，"
            "不能单独解释为节奏问题。",
            "",
            "## 3. 漏检分类统计",
            "",
            "分类是多标签的（一条漏检可属于多个类型）；下表先给出多标签计数，"
            "再给出互斥主分类计数。主分类按固定优先级取第一个命中的标签，"
            "因此主分类合计严格等于漏检总数。",
            "",
            "### 多标签分类（可重叠，占漏检比例）",
            "",
        ]
    )
    missed_total = max(1, int(aggregate["missed_reference_notes"]))
    multilabel = aggregate["miss_multilabel_category_counts"]
    lines.extend(
        _markdown_table(
            ["类别", "漏检数", "占漏检比例"],
            [
                [
                    f"{CATEGORY_LABELS_ZH.get(label, label)} (`{label}`)",
                    str(count),
                    _percent(count / missed_total),
                ]
                for label, count in multilabel.items()
            ],
        )
    )
    lines.extend(["", "### 互斥主分类（按优先级，合计=漏检总数）", ""])
    primary = aggregate["miss_primary_category_counts"]
    lines.extend(
        _markdown_table(
            ["主分类", "漏检数", "占漏检比例"],
            [
                [
                    f"{CATEGORY_LABELS_ZH.get(label, label)} (`{label}`)",
                    str(primary[label]),
                    _percent(primary[label] / missed_total),
                ]
                for label in PRIMARY_CATEGORIES
            ],
        )
    )
    lines.extend(["", "### 分夹具主分类", ""])
    primary_rows = []
    for fixture in fixtures:
        counts = fixture["recall_diagnostics"]["summary"][
            "miss_primary_category_counts"
        ]
        primary_rows.append(
            [fixture["name"]]
            + [str(counts[label]) for label in PRIMARY_CATEGORIES]
        )
    lines.extend(
        _markdown_table(
            [
                "夹具",
                "弱音/低力度",
                "装饰音/短音",
                "和弦内声部",
                "密集复调",
                "长音/重叠",
                "其他",
            ],
            primary_rows,
        )
    )
    lines.extend(
        [
            "",
            "阈值/口径：",
            "",
            f"- 弱音：参考 MIDI velocity ≤ {DEFAULT_THRESHOLDS.low_velocity_max}。",
            f"- 快速装饰音/短音：标注时值 ≤ {DEFAULT_THRESHOLDS.short_note_max_duration_s:g} s 或 flag 含 `ornament`。",
            f"- 和弦内声部：同时起音簇（锚点 35 ms 内，≥3 个音符）中音高严格位于最低—最高之间。",
            f"- 同时起音密集复调：同一同时起音簇 ≥ {DEFAULT_THRESHOLDS.dense_onset_min_notes} 个参考音符。",
            f"- 长音/重叠音：时值 ≥ {DEFAULT_THRESHOLDS.long_note_min_duration_s:g} s，或与另一参考音符重叠 ≥ {DEFAULT_THRESHOLDS.overlap_min_duration_s:g} s。",
            "- 音区：低音区 ≤ B2（MIDI 47）、中音区 C3–B4（MIDI 48–71）、高音区 ≥ C5（MIDI 72）；"
            "音区是独立维度，不参与上述主分类优先级。",
            "- 上述阈值是描述性诊断口径，不是优化后阈值；未修改任何识别/清理阈值。",
            "",
            "### 分层召回（汇总三段真实钢琴；召回 = 正确 / 参考）",
            "",
        ]
    )
    for title, dimension, label_map in (
        ("音区", "pitch_region", {"bass": "低音区", "mid": "中音区", "treble": "高音区"}),
        ("力度（MIDI velocity）", "velocity", None),
        ("标注时值", "duration", None),
        ("同时起音簇中的位置（声部代理，不是人工真值声部）", "chord_position", None),
        ("同时起音簇大小", "onset_cluster_size", None),
        ("起音时已发声音符数（重叠代理）", "overlap_at_onset_count", None),
        ("与其他参考音符最大重叠时长", "max_overlap", None),
    ):
        lines.extend([f"**{title}**", ""])
        lines.extend(
            _markdown_table(
                ["分层", "参考", "正确", "漏检", "召回率"],
                _strata_rows(strata[dimension], label_map),
            )
        )
        lines.append("")

    lines.extend(
        [
            "## 4. 音频局部能量、CQT 基频与 Basic Pitch 激活证据",
            "",
            "以下证据针对被漏检的参考音符测量，并给出正确识别音符的同口径对照；"
            "每个漏检音符的逐项数值在 JSON 的 `reference_notes[].evidence` 中。",
            "",
            "- **局部音频能量**：预处理后的 22050 Hz 单声道波形，从参考音符起音到"
            " `min(标注结束, 起音+0.15 s)` 的 RMS 与峰值；相对 dB 为相对整曲 RMS。",
            "- **CQT 基频**：已有的 `compute_cqt_pitch_energy` 基频能量网格，"
            "取该参考 MIDI 音高在音符窗口内的峰值/均值（原模型/后处理未改）。",
            "- **Basic Pitch 激活**：该参考音高的 `note_activations` 在音符窗口内"
            "（起音到 min(标注结束, 起音+0.15 s)）的峰值/均值/达到阈值帧数；"
            "`onset_activations` 在参考起音 ±0.05 s 的峰值。只有窗口内真实采样帧"
            "参与这些统计和阈值判断。",
            "- **Fallback 与 unavailable**：窗口内无采样帧时，保留最近帧的数值到"
            " `*_window_fallback` 供人工查看，但不计入窗口峰值/均值、阈值帧数、"
            "分层或激活判断；该模态窗口标记为 `fallback_outside_window`，阈值状态"
            "标记为 `unavailable`。连时间轴采样帧也不存在时记为 `unavailable_no_pitch_frames`。",
            "- **解码重放证据**：用同一份内存激活与同一配置重跑 `decode_note_events`，"
            "其候选数必须与流水线 `pitch.decoded_notes` 一致；重放结果仅用于定位阶段。",
            "",
            "### 正确识别 vs 漏检：证据分布（中位数 / 均值）",
            "",
        ]
    )
    evidence_analysis = aggregate["evidence_analysis"]
    evidence_rows = []
    for key, label, digits in (
        ("audio_rms_dbfs", "局部 RMS (dBFS)", 3),
        ("audio_rms_relative_to_track_db", "局部 RMS 相对整曲 (dB)", 3),
        ("cqt_fundamental_peak", "CQT 基频峰值", 5),
        ("cqt_fundamental_mean", "CQT 基频均值", 5),
        ("note_activation_peak", "Basic Pitch 音符激活峰值", 4),
        ("note_activation_mean", "Basic Pitch 音符激活均值", 4),
        ("onset_activation_peak", "Basic Pitch onset 激活峰值", 4),
        ("note_activation_frames_ge_frame_threshold", "音符窗口内 ≥frame 阈值帧数", 2),
    ):
        matched_value = evidence_analysis["matched"][key]
        missed_value = evidence_analysis["missed"][key]
        evidence_rows.append(
            [
                label,
                f"{_format_number(matched_value['median'], digits)} / {_format_number(matched_value['mean'], digits)}",
                f"{_format_number(missed_value['median'], digits)} / {_format_number(missed_value['mean'], digits)}",
            ]
        )
    lines.extend(
        _markdown_table(
            ["证据", "正确识别（中位数 / 均值）", "漏检（中位数 / 均值）"],
            evidence_rows,
        )
    )
    window_counts = evidence_analysis.get("evidence_window_counts", {})
    if window_counts:
        lines.extend(
            [
                "",
                "### 窗口有效性（分别统计有效窗口、fallback 窗口与不可用窗口）",
                "",
                "下表为漏检音符；有效窗口才进入上述分布、阈值判断和分层。"
                "fallback 数值仅保留在逐音符 JSON 供人工诊断。",
                "",
            ]
        )
        window_rows = []
        for prefix, label in (
            ("note_activation", "Basic Pitch 音符激活窗口"),
            ("onset_activation", "Basic Pitch onset 激活窗口"),
            ("cqt_fundamental", "CQT 基频窗口"),
        ):
            counts = window_counts.get(prefix, {}).get("missed", {})
            window_rows.append(
                [
                    label,
                    str(counts.get("reference_notes", 0)),
                    str(counts.get("valid_window", 0)),
                    str(counts.get("fallback_outside_window", 0)),
                    str(counts.get("unavailable", 0)),
                ]
            )
        lines.extend(
            _markdown_table(
                ["模态", "漏检参考", "有效窗口", "fallback 窗口", "不可用窗口"],
                window_rows,
            )
        )
    lines.extend(
        [
            "",
            "### 激活阈值观察",
            "",
            f"- frame 阈值：{_format_number(evidence_analysis.get('frame_threshold'), 3)}；"
            f"onset 阈值：{_format_number(evidence_analysis.get('onset_threshold'), 3)}。",
            f"- 漏检中，音符窗口内没有任何达到 frame 阈值的帧："
            f"**{evidence_analysis['missed_activation_flags']['no_note_frame_at_or_above_frame_threshold']}** 条；"
            "峰值达到 frame 阈值："
            f"**{evidence_analysis['missed_activation_flags']['note_activation_peak_at_or_above_frame_threshold']}** 条。",
            f"- 漏检中，onset 激活峰值低于 onset 阈值："
            f"**{evidence_analysis['missed_activation_flags']['onset_activation_peak_below_onset_threshold']}** 条。",
            f"- 因没有有效窗口帧而标记为阈值 `unavailable` 的漏检："
            f"frame **{evidence_analysis['missed_activation_flags']['note_activation_threshold_unavailable']}** 条、"
            f"onset **{evidence_analysis['missed_activation_flags']['onset_activation_threshold_unavailable']}** 条；"
            "其中音符窗口 fallback 被排除出阈值判断的分别为 "
            f"**{evidence_analysis['missed_activation_flags']['note_activation_window_fallback_excluded_from_threshold']}** / "
            f"**{evidence_analysis['missed_activation_flags']['onset_activation_window_fallback_excluded_from_threshold']}** 条。"
            "这些不计入“有激活”或“无激活”，只记为不可用。",
            "",
            "### 证据分层召回",
            "",
        ]
    )
    for title, key in (
        ("局部音频能量（相对整曲 dB）", "local_energy_relative_to_track_db"),
        ("Basic Pitch 音符激活峰值", "note_activation_peak"),
        ("Basic Pitch onset 激活峰值", "onset_activation_peak"),
        ("CQT 基频峰值", "cqt_fundamental_peak"),
    ):
        lines.extend([f"**{title}**", ""])
        lines.extend(
            _markdown_table(
                ["分层", "参考", "正确", "漏检", "召回率"],
                _strata_rows(evidence_analysis["strata"][key]),
            )
        )
        lines.append("")

    breakdown = aggregate.get("evidence_group_breakdown", {})
    if breakdown:
        lines.extend(
            [
                "### 证据组 × 互斥主分类（条数）",
                "",
                "证据组按“是否有解码候选但最终未匹配 → 有效窗口是否达到 frame 阈值”归类；"
                "注意有解码候选但未匹配不等于候选已经丢失，精确阶段见下节追踪；"
                "各行总数合计为漏检总数。",
                "",
            ]
        )
        glyph = {
            "decoded_candidate_unmatched_in_raw_output": "有解码候选但未匹配 raw 输出",
            "no_decoded_candidate_window_unavailable": "无候选且阈值窗口不可用",
            "no_decoded_candidate_no_frame_activation": "无候选且无 ≥阈值帧",
            "no_decoded_candidate_but_frame_activation": "无候选但有 ≥阈值帧",
        }
        group_rows = []
        for key, label in glyph.items():
            row = breakdown.get(key, {})
            group_rows.append(
                [
                    label,
                    str(row.get("count", 0)),
                    str(row.get("weak_or_low_velocity", 0)),
                    str(row.get("fast_ornament_or_short", 0)),
                    str(row.get("chord_inner_voice", 0)),
                    str(row.get("simultaneous_dense_polyphony", 0)),
                    str(row.get("long_or_overlapping", 0)),
                    str(row.get("other_unclassified", 0)),
                ]
            )
        lines.extend(
            _markdown_table(
                [
                    "证据组",
                    "合计",
                    "弱音/低力度",
                    "短音/装饰音",
                    "内声部",
                    "密集复调",
                    "长音/重叠",
                    "其他",
                ],
                group_rows,
            )
        )
        lines.append("")

    trace_summary = aggregate.get("decoded_candidate_trace_summary")
    if trace_summary:
        lines.extend(
            [
                "### 解码候选阶段追踪（终点：`result.notes`）",
                "",
                "仅对新解码候选、事件融合和声部分配做只读快照，并以解码候选索引"
                "逐一映射到最终 `result.notes`；不改变音符输出，也不改变任何阈值。"
                "终点就是官方评估使用的 raw/off 音符，cleanup 副本、量化和 MIDI 导出"
                "发生在其后，均不算作这些漏检候选的损失阶段。",
                "",
            ]
        )
        stage_rows = []
        for item in trace_summary.get("stage_flow", []):
            stage_rows.append(
                [
                    f"`{item['stage']}`",
                    "—" if item["stage"] == "decoded_candidates" else str(item.get("input_notes", 0)),
                    str(item.get("output_notes", 0)),
                    str(item.get("lost_candidates", 0)),
                ]
            )
        if stage_rows:
            lines.extend(
                _markdown_table(
                    ["阶段", "输入候选", "输出候选", "本阶段终止候选"],
                    stage_rows,
                )
            )
            lines.append("")
        all_trace = trace_summary["all_decoded_candidates"]
        missed_trace = trace_summary["missed_reference_decoded_candidates"]
        all_stages = all_trace.get("by_loss_stage", {})
        missed_stages = missed_trace.get("by_loss_stage", {})
        missed_onset = missed_trace.get(
            "reached_result_notes_onset_abs_error_ms", {}
        )
        cleanup_all = (
            all_stages.get("same_pitch_cleanup_1", 0)
            + all_stages.get("same_pitch_cleanup_2", 0)
        )
        cleanup_missed = (
            missed_stages.get("same_pitch_cleanup_1", 0)
            + missed_stages.get("same_pitch_cleanup_2", 0)
        )
        lines.extend(
            [
                f"- **全部解码候选**：{all_trace.get('total_candidates', 0)} 个中，"
                f"**{all_trace.get('reached_result_notes', 0)}** 个到达 `result.notes`，"
                f"**{all_trace.get('lost_before_result_notes', 0)}** 个在到达前消失。"
                f"消失阶段：同音高清理合并/去重 {cleanup_all}（第一次 "
                f"{all_stages.get('same_pitch_cleanup_1', 0)}、第二次 "
                f"{all_stages.get('same_pitch_cleanup_2', 0)}）、泛音过滤 "
                f"{all_stages.get('overtone_filtered', 0)}；声部未分配 0。"
                f"仍未确定的候选数为 **{all_trace.get('unknown_candidates', 0)}**。",
                f"- **{missed_trace.get('count', 0)} 条有解码候选但漏检的核对**："
                "这些 `decoded_candidate_outcome` "
                f"只表示 raw 输出没有官方匹配，{missed_trace.get('count', 0)} 条中有 "
                f"**{missed_trace.get('lost_before_result_notes', 0)}** 条确实在到达 "
                f"`result.notes` 前消失：同音高清理合并 {cleanup_missed}"
                f"（第一次 {missed_stages.get('same_pitch_cleanup_1', 0)}、第二次 "
                f"{missed_stages.get('same_pitch_cleanup_2', 0)}）、泛音过滤 "
                f"{missed_stages.get('overtone_filtered', 0)}；全部是 "
                "`merged_same_pitch_continuation` 或 `filtered_overtone`，没有"
                "声部未分配，也**没有 `unknown`**。",
                f"- **仍在 raw 输出但未匹配**：另有 "
                f"**{missed_trace.get('reached_result_notes_but_unmatched', 0)}** 条"
                "在 `result.notes` 中仍能找到对应的一对一候选，不是解码后丢失；"
                "其最终起音绝对偏差为 "
                f"**{_format_number(missed_onset.get('min'), 3)}–"
                f"{_format_number(missed_onset.get('max'), 3)} ms**"
                f"（中位数 {_format_number(missed_onset.get('median'), 3)} ms），"
                f"其中 {missed_trace.get('reached_result_notes_onset_outside_official_tolerance', 0)} 条"
                "超出 50 ms 官方匹配容差。它们应归因于最终 raw 输出的起音偏差，"
                "而不是融合删除了候选；是否由起音对齐造成仍需单独核验。",
            ]
        )
        if all_trace.get("unknown_candidates", 0):
            lines.append(
                "- 无法从快照确定第二阶段分支的候选继续标记为 `disposition: unknown`，"
                "不会强行归到某个清理规则。"
            )
        lines.append("")

    support = aggregate.get("evidence_support_counts", {})
    trace_support = "- **解码候选阶段追踪**：本次报告未包含候选阶段追踪结果。"
    if trace_summary:
        missed_trace = trace_summary["missed_reference_decoded_candidates"]
        all_trace = trace_summary["all_decoded_candidates"]
        trace_support = (
            f"- **解码候选阶段追踪**：{missed_trace.get('count', 0)} 条有解码候选但"
            f"漏检的参考音符中，**{missed_trace.get('lost_before_result_notes', 0)}** 条"
            f"确实在 `result.notes` 前消失（同音高清理合并 "
            f"{missed_trace.get('by_loss_stage', {}).get('same_pitch_cleanup_1', 0) + missed_trace.get('by_loss_stage', {}).get('same_pitch_cleanup_2', 0)}、"
            f"泛音过滤 {missed_trace.get('by_loss_stage', {}).get('overtone_filtered', 0)}）；"
            f"其余 **{missed_trace.get('reached_result_notes_but_unmatched', 0)}** 条"
            "仍在 `result.notes` 中，只是最终起音偏差超出 50 ms 官方匹配容差，"
            "并不是候选被融合或声部阶段删除。全量 "
            f"{all_trace.get('total_candidates', 0)} 个解码候选中有 "
            f"{all_trace.get('lost_before_result_notes', 0)} 个在到达 `result.notes` 前"
            f"消失，声部未分配 0，仍标为 `unknown` 的候选 "
            f"**{all_trace.get('unknown_candidates', 0)}** 条。追踪以 `result.notes` "
            "为终点，不把其后的 cleanup 副本或 MIDI 导出列为损失阶段。"
        )
    lines.extend(
        [
            "## 5. 证据支持与待调查",
            "",
            "这里把“有直接测量证据支持的定位”与“只能待调查”分开；"
            "即使有证据，也不等于经试听确认的因果结论。",
            "",
            "### 有直接测量证据支持的定位",
            "",
            trace_support,
            f"- **模型/解码输入未达到阈值**：{support.get('missed_without_decoded_candidate_and_no_frame_activation_ge_threshold', 0)} 条"
            "漏检既无解码候选，其参考音高在**有效音符窗口**内也没有任何帧达到 frame 阈值；"
            f"另有 {support.get('missed_with_onset_activation_peak_below_onset_threshold', 0)} 条"
            "漏检的 onset 激活峰值低于 onset 阈值。这些是模型激活层面的直接测量事实。",
            f"- **窗口证据不可用**：{support.get('missed_with_note_activation_threshold_unavailable', 0)} 条"
            "漏检没有有效音符窗口帧，阈值状态明确为 `unavailable`，不能判为有激活或"
            f"无激活；其中 {support.get('missed_with_note_activation_window_fallback_excluded_from_threshold', 0)} 条"
            "保留了最近帧 fallback 数值，但已从阈值与分布中排除。这些 fallback "
            "只供人工诊断，不进入激活结论。",
            f"- **无解码候选但激活已达到 frame 阈值**：{support.get('missed_without_decoded_candidate_but_frame_activation_ge_threshold', 0)} 条。"
            "这说明不能简单归因为“整段激活都低于阈值”；可能还与 onset 峰值、最短时长、"
            "同音高去重或候选覆盖有关，列为待调查。",
            f"- **音高错配候选**：{support.get('missed_with_pitch_mismatch_hypothesis', 0)} 条漏检有"
            "同起音窗口、不同音高的未使用检出作一对一候选；**起音偏差候选**："
            f"{support.get('missed_with_onset_deviation_hypothesis', 0)} 条漏检有同音高、"
            "起音在 50–250 ms 外的未使用检出。两项都是待核验的假设，不改变官方匹配。",
            "- 上述 `note_activation_peak`、`onset_activation_peak`、`cqt_fundamental_*` "
            "与局部 RMS 都是有效窗口内测得的数值（fallback 单列且不参与阈值）；"
            "它们描述关联，不单独证明原因。",
            "",
            "### 只能归为待调查",
            "",
            f"- **无任何诊断候选**：{support.get('missed_without_any_hypothesis', 0)} 条漏检"
            "（没有同起音的音高错配候选，也没有 250 ms 内同音高的起音偏差候选）。"
            "这些只能结合逐音符激活/音频证据继续人工试听和调查，不能从本报表直接归因。",
            f"- **主分类为其他无法归类**：{aggregate['miss_primary_category_counts'].get('other_unclassified', 0)} 条"
            "漏检没有命中弱音、短音、内声部、密集同时起音或长音/重叠标签；这并不表示它们“不弱、不短”，"
            "只是未落入当前描述性阈值。",
            "- 音频能量较低、短时值、内声部等分类是相关分层；不能把“处于该类别”直接写成"
            "已确认的漏检原因。",
            "- 真实参考 MIDI 所有音符都在 channel 0，**没有独立的人工声部真值**；"
            "`chord_position` 只是同时起音簇中位置的高/中/低代理。",
            "",
            "## 6. 漏检明细与复现",
            "",
            "完整逐音符明细在机器可读 JSON 中：`reference_notes` 包含每个参考音符"
            "（`status` 为 `matched` 或 `missed`）。每个 `missed` 条目包含"
            "`start_s`、`end_s`、`duration_ms`、`pitch`、`pitch_name`、`velocity`、"
            "`pitch_region`、`miss_categories`、`miss_primary_category`、"
            "`detection_hypothesis`、`basic_pitch_decoded_candidate`、"
            "`decoded_candidate_outcome` 信息，以及 `evidence` 子对象中的"
            "局部 RMS、CQT 基频、Basic Pitch 音符/onset 激活值。`estimated_notes` 包含"
            "每个检出音符（`status` 为 `matched` 或 `extra`）及配对的参考索引。",
            "证据的窗口有效性和 fallback 数值在 `evidence` 的 `*_window_status`、"
            "`*_threshold_status`、`*_window_frames`、`*_window_fallback` 字段中；"
            "`decoded_candidate_trace` 给出该漏检对应解码候选的阶段/处置，"
            "完整逐候选一对一追踪位于 `recall_diagnostics.decoded_candidate_trace`。",
            "",
            "复现命令（在仓库根目录）：",
            "",
            "```powershell",
            ".\\.venv\\Scripts\\python.exe -m transcription_engine piano-recall-diagnostics `",
            "  --output-dir outputs\\piano_recall_diagnostics",
            ".\\.venv\\Scripts\\python.exe -m transcription_engine piano-benchmark --suite real `",
            "  --output-dir outputs\\piano_recall_regression",
            ".\\.venv\\Scripts\\python.exe -m pytest -q",
            "```",
            "",
            "本报告与已提交的 JSON 是同一诊断模块生成的两个视图；"
            "JSON 位于 `docs/benchmarks/piano_recall_diagnostics.json`。",
            "",
            "## 7. 局限",
            "",
        ]
    )
    lines.extend([f"- {item}" for item in report.get("limitations", [])])
    lines.append("")
    return "\n".join(lines)
