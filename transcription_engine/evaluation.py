"""Reference-based note and beat metrics for labelled evaluation only."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .models import NoteEvent


def _as_notes(values: Sequence[NoteEvent | dict[str, Any]]) -> list[NoteEvent]:
    output: list[NoteEvent] = []
    for value in values:
        if isinstance(value, NoteEvent):
            output.append(value)
        else:
            output.append(NoteEvent.from_dict(dict(value)))
    return output


def _matched_pairs(
    reference: Sequence[NoteEvent],
    estimate: Sequence[NoteEvent],
    *,
    onset_tolerance_s: float,
) -> list[tuple[int, int]]:
    """Maximum-cardinality, then minimum-error, bipartite note matching."""
    n_ref, n_est = len(reference), len(estimate)
    if not n_ref or not n_est:
        return []
    if n_ref * n_est > 4_000_000:
        # Avoid a huge dense cost matrix on extremely long transcriptions.
        return _greedy_note_matching(reference, estimate, onset_tolerance_s)
    invalid_cost = 1.0e6
    cost = np.full((n_ref, n_est), invalid_cost, dtype=np.float64)
    for i, ref in enumerate(reference):
        for j, est in enumerate(estimate):
            if ref.pitch != est.pitch:
                continue
            delta = abs(ref.start - est.start)
            if delta > onset_tolerance_s:
                continue
            cost[i, j] = delta + 0.05 * abs(ref.end - est.end)
    rows, columns = linear_sum_assignment(cost)
    return [
        (int(row), int(column))
        for row, column in zip(rows, columns)
        if cost[row, column] < invalid_cost
    ]


def _greedy_note_matching(
    reference: Sequence[NoteEvent],
    estimate: Sequence[NoteEvent],
    onset_tolerance_s: float,
) -> list[tuple[int, int]]:
    candidates: list[tuple[float, int, int]] = []
    for i, ref in enumerate(reference):
        for j, est in enumerate(estimate):
            if ref.pitch == est.pitch:
                delta = abs(ref.start - est.start)
                if delta <= onset_tolerance_s:
                    candidates.append((delta + 0.05 * abs(ref.end - est.end), i, j))
    candidates.sort()
    used_ref: set[int] = set()
    used_est: set[int] = set()
    selected: list[tuple[int, int]] = []
    for _cost, i, j in candidates:
        if i in used_ref or j in used_est:
            continue
        used_ref.add(i)
        used_est.add(j)
        selected.append((i, j))
    return selected


def _event_match_f1(
    reference: Sequence[float], estimate: Sequence[float], tolerance_s: float
) -> dict[str, float]:
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    if not len(ref) or not len(est):
        precision = 0.0 if len(est) else (1.0 if not len(ref) else 0.0)
        recall = 0.0 if len(ref) else (1.0 if not len(est) else 0.0)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "matched": 0,
            "mean_abs_error_ms": None,
        }
    cost = np.full((len(ref), len(est)), 1.0e6, dtype=np.float64)
    for i, ref_value in enumerate(ref):
        for j, est_value in enumerate(est):
            delta = abs(ref_value - est_value)
            if delta <= tolerance_s:
                cost[i, j] = delta
    rows, columns = linear_sum_assignment(cost)
    pairs = [
        (int(row), int(column))
        for row, column in zip(rows, columns)
        if cost[row, column] < 1.0e6
    ]
    precision = len(pairs) / len(est)
    recall = len(pairs) / len(ref)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    errors = [abs(float(ref[i]) - float(est[j])) for i, j in pairs]
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "matched": int(len(pairs)),
        "mean_abs_error_ms": round(float(np.mean(errors)) * 1000.0, 3) if errors else None,
    }


def _active_pitch_iou(
    reference: Sequence[NoteEvent],
    estimate: Sequence[NoteEvent],
    *,
    hop_s: float = 0.01,
) -> dict[str, float]:
    end = max(
        [note.end for note in reference] + [note.end for note in estimate] + [0.0]
    )
    if end <= 0:
        return {
            "frame_pitch_precision": 0.0,
            "frame_pitch_recall": 0.0,
            "frame_pitch_f1": 0.0,
            "pitch_accuracy": 0.0,
        }
    grid = np.arange(0.0, end + hop_s * 0.5, hop_s, dtype=np.float64)
    ref_active = np.zeros((len(grid), 128), dtype=np.bool_)
    est_active = np.zeros((len(grid), 128), dtype=np.bool_)
    for target, notes in ((ref_active, reference), (est_active, estimate)):
        for note in notes:
            if not 0 <= note.pitch < 128:
                continue
            left = int(np.searchsorted(grid, note.start, side="left"))
            right = int(np.searchsorted(grid, note.end, side="left"))
            target[left:right, note.pitch] = True
    true_positive = int(np.count_nonzero(ref_active & est_active))
    false_positive = int(np.count_nonzero(~ref_active & est_active))
    false_negative = int(np.count_nonzero(ref_active & ~est_active))
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = true_positive + false_positive + false_negative
    return {
        "frame_pitch_precision": float(precision),
        "frame_pitch_recall": float(recall),
        "frame_pitch_f1": float(f1),
        "pitch_accuracy": float(true_positive / union) if union else 1.0,
    }


def evaluate_transcription(
    reference_notes: Sequence[NoteEvent | dict[str, Any]],
    estimated_notes: Sequence[NoteEvent | dict[str, Any]],
    *,
    reference_beats: Sequence[float] | None = None,
    estimated_beats: Sequence[float] | None = None,
    onset_tolerance_s: float = 0.05,
    beat_tolerance_s: float = 0.07,
    frame_hop_s: float = 0.01,
) -> dict[str, Any]:
    """Compute note P/R/F1 (exact MIDI pitch + onset tolerance), timing errors,
    frame-level pitch accuracy and optional beat F1.

    ``pitch_accuracy`` is the Jaccard/IoU of active-pitch frames at 10 ms
    resolution.  ``ref/est`` note precision/recall use the common MIR note
    matching convention: exact pitch and absolute onset error <= tolerance;
    note offset is scored separately rather than required for a match.
    """
    reference = _as_notes(reference_notes)
    estimate = _as_notes(estimated_notes)
    pairs = _matched_pairs(reference, estimate, onset_tolerance_s=onset_tolerance_s)
    n_ref, n_est, matched = len(reference), len(estimate), len(pairs)
    precision = matched / n_est if n_est else (1.0 if not n_ref else 0.0)
    recall = matched / n_ref if n_ref else (1.0 if not n_est else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    onset_errors = [abs(reference[i].start - estimate[j].start) for i, j in pairs]
    offset_errors = [abs(reference[i].end - estimate[j].end) for i, j in pairs]
    result: dict[str, Any] = {
        "note_precision": float(precision),
        "note_recall": float(recall),
        "note_f1": float(f1),
        "matched_notes": int(matched),
        "reference_notes": n_ref,
        "estimated_notes": n_est,
        "onset_error_ms_mean": (
            round(float(np.mean(onset_errors)) * 1000.0, 3) if onset_errors else None
        ),
        "onset_error_ms_median": (
            round(float(np.median(onset_errors)) * 1000.0, 3) if onset_errors else None
        ),
        "onset_bias_ms_mean": (
            round(float(np.mean([estimate[j].start - reference[i].start for i, j in pairs])) * 1000.0, 3)
            if pairs
            else None
        ),
        "offset_error_ms_mean": (
            round(float(np.mean(offset_errors)) * 1000.0, 3) if offset_errors else None
        ),
        "offset_error_ms_median": (
            round(float(np.median(offset_errors)) * 1000.0, 3) if offset_errors else None
        ),
        "onset_tolerance_s": float(onset_tolerance_s),
    }
    result.update(_active_pitch_iou(reference, estimate, hop_s=frame_hop_s))
    if reference_beats is not None or estimated_beats is not None:
        beat_result = _event_match_f1(
            reference_beats or [], estimated_beats or [], beat_tolerance_s
        )
        result.update(
            {
                "beat_precision": beat_result["precision"],
                "beat_recall": beat_result["recall"],
                "beat_f1": beat_result["f1"],
                "beat_matched": beat_result["matched"],
                "beat_mean_abs_error_ms": beat_result["mean_abs_error_ms"],
                "beat_tolerance_s": float(beat_tolerance_s),
            }
        )
    return result


def round_metrics(metrics: dict[str, Any], digits: int = 5) -> dict[str, Any]:
    """Round only floats for compact JSON/Markdown reports."""
    output: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, float) and math.isfinite(value):
            output[key] = round(value, digits)
        else:
            output[key] = value
    return output
