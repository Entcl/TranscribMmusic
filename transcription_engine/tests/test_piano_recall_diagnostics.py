from __future__ import annotations

import json

import numpy as np
import pytest

from transcription_engine.evaluation import evaluate_transcription
from transcription_engine.models import NoteEvent
from transcription_engine.piano_recall_diagnostics import (
    PRIMARY_CATEGORIES,
    _evidence_group_breakdown,
    _evidence_support_summary,
    compute_note_evidence,
    diagnose_note_recall,
    render_piano_recall_diagnostics,
    summarize_note_evidence,
    trace_decoded_candidate_stages,
)
from transcription_engine.event_fusion import fuse_note_events
from transcription_engine import TranscriptionConfig


def _note(
    pitch: int,
    start: float,
    end: float,
    *,
    velocity: int = 84,
) -> NoteEvent:
    return NoteEvent(
        pitch=pitch,
        start=start,
        end=end,
        velocity=velocity,
        confidence=1.0,
        flags=("reference_annotation",),
    )


def test_diagnosis_never_assigns_one_estimate_twice():
    reference = [
        _note(60, 0.10, 0.40),
        _note(60, 0.10, 0.40),
    ]
    estimate = [_note(60, 0.11, 0.40)]
    diagnosis = diagnose_note_recall(reference, estimate)
    summary = diagnosis["summary"]

    assert summary["matched_notes"] == 1
    assert summary["missed_reference_notes"] == 1
    assert summary["extra_estimated_notes"] == 0
    assert summary["count_identity"]["matched_plus_missed_equals_reference"]
    assert summary["count_identity"]["matched_plus_extra_equals_estimated"]
    assert summary["count_identity"]["reference_indices_are_one_to_one"]

    matched = [
        item for item in diagnosis["reference_notes"] if item["status"] == "matched"
    ]
    assert len(matched) == 1
    assert matched[0]["matched_estimate_index"] == 0
    assert len(
        {
            item["matched_estimate_index"]
            for item in diagnosis["reference_notes"]
            if item["status"] == "matched"
        }
    ) == len(matched)
    assert sum(
        1 for item in diagnosis["estimated_notes"] if item["status"] == "matched"
    ) == 1


def test_diagnosis_separates_misses_extras_pitch_onset_and_duration_errors():
    reference = [
        _note(60, 0.00, 0.50, velocity=80),
        _note(64, 1.00, 1.30, velocity=80),
        _note(67, 2.00, 2.30, velocity=80),
        _note(69, 3.00, 3.20, velocity=20),
    ]
    estimate = [
        _note(60, 0.02, 0.63, velocity=80),
        _note(65, 1.01, 1.30, velocity=80),
        _note(67, 2.12, 2.30, velocity=80),
        _note(72, 4.00, 4.20, velocity=80),
    ]
    diagnosis = diagnose_note_recall(reference, estimate)
    summary = diagnosis["summary"]
    metrics = evaluate_transcription(reference, estimate)

    assert summary["matched_notes"] == metrics["matched_notes"] == 1
    assert summary["missed_reference_notes"] == 3
    assert summary["extra_estimated_notes"] == 3
    assert (
        summary["matched_notes"] + summary["missed_reference_notes"]
        == len(reference)
    )
    assert summary["matched_notes"] + summary["extra_estimated_notes"] == len(estimate)
    assert summary["count_identity"]["reference_indices_are_one_to_one"]
    assert summary["miss_hypothesis_counts"] == {
        "pitch_mismatch_candidate": 1,
        "onset_deviation_candidate": 1,
        "no_candidate_hypothesis": 1,
    }

    outcomes = {item["reference_index"]: item for item in diagnosis["reference_notes"]}
    assert outcomes[0]["status"] == "matched"
    assert outcomes[0]["onset_error_ms"] == pytest.approx(20.0, abs=0.01)
    assert outcomes[0]["duration_abs_error_ms"] == pytest.approx(110.0, abs=0.01)
    assert outcomes[0]["offset_error_ms"] == pytest.approx(130.0, abs=0.01)
    assert summary["pair_error_summary"]["duration_error_over_100ms"] == 1
    assert summary["pair_error_summary"]["release_offset_over_100ms"] == 1

    pitch_miss = outcomes[1]
    assert pitch_miss["status"] == "missed"
    assert pitch_miss["detection_hypothesis"]["kind"] == "pitch_mismatch_candidate"
    assert pitch_miss["detection_hypothesis"]["estimated_note_index"] == 1
    assert pitch_miss["detection_hypothesis"]["pitch_difference_semitones"] == 1

    onset_miss = outcomes[2]
    assert onset_miss["status"] == "missed"
    assert (
        onset_miss["detection_hypothesis"]["kind"] == "onset_deviation_candidate"
    )
    assert onset_miss["detection_hypothesis"]["estimated_note_index"] == 2
    assert onset_miss["detection_hypothesis"]["onset_error_ms"] == pytest.approx(
        120.0, abs=0.01
    )
    assert outcomes[3]["status"] == "missed"
    assert outcomes[3]["detection_hypothesis"] is None

    estimates = {item["estimated_index"]: item for item in diagnosis["estimated_notes"]}
    assert estimates[0]["status"] == "matched"
    assert estimates[0]["matched_reference_index"] == 0
    assert estimates[1]["status"] == "extra"
    assert estimates[1]["diagnostic_link"] == {
        "kind": "pitch_mismatch_candidate",
        "reference_index": 1,
    }
    assert estimates[2]["diagnostic_link"] == {
        "kind": "onset_deviation_candidate",
        "reference_index": 2,
    }
    assert estimates[3]["status"] == "extra"
    assert estimates[3]["diagnostic_link"] is None


def test_primary_miss_categories_sum_to_missed_notes():
    # One missed note for each requested (mutually exclusive primary) category.
    reference = [
        _note(60, 0.0, 0.30, velocity=20),  # weak / low velocity
        _note(61, 1.0, 1.05, velocity=90),  # fast ornament / short
        _note(60, 2.0, 2.30),
        _note(64, 2.0, 2.30),  # middle note of a 3-note chord: inner voice
        _note(67, 2.0, 2.30),
        _note(60, 3.0, 3.30),
        _note(64, 3.0, 3.30),
        _note(67, 3.0, 3.30),
        _note(72, 3.0, 3.30),  # highest note of a 4-note simultaneous cluster
        _note(60, 4.0, 4.60),  # long note
        _note(60, 5.0, 5.20),  # none of the defined tags: other
    ]
    estimate = [
        _note(60, 2.0, 2.30),
        _note(67, 2.0, 2.30),
        _note(60, 3.0, 3.30),
        _note(64, 3.0, 3.30),
        _note(67, 3.0, 3.30),
    ]
    diagnosis = diagnose_note_recall(reference, estimate)
    summary = diagnosis["summary"]
    counts = summary["miss_primary_category_counts"]

    assert summary["matched_notes"] == 5
    assert summary["missed_reference_notes"] == 6
    assert sum(counts.values()) == summary["missed_reference_notes"]
    assert set(counts) == set(PRIMARY_CATEGORIES)
    assert counts == {
        "weak_or_low_velocity": 1,
        "fast_ornament_or_short": 1,
        "chord_inner_voice": 1,
        "simultaneous_dense_polyphony": 1,
        "long_or_overlapping": 1,
        "other_unclassified": 1,
    }
    multilabel = summary["miss_multilabel_category_counts"]
    assert multilabel["weak_or_low_velocity"] == 1
    assert multilabel["fast_ornament_or_short"] == 1
    assert multilabel["chord_inner_voice"] == 1
    assert multilabel["simultaneous_dense_polyphony"] == 1
    assert multilabel["long_or_overlapping"] >= 3

    outcomes = {item["reference_index"]: item for item in diagnosis["reference_notes"]}
    inner = outcomes[3]
    assert inner["status"] == "missed"
    assert inner["simultaneous_onset_cluster_size"] == 3
    assert inner["chord_position"] == "inner"
    assert "chord_inner_voice" in inner["miss_categories"]
    dense = outcomes[8]
    assert dense["simultaneous_onset_cluster_size"] == 4
    assert dense["chord_position"] == "highest"
    assert "simultaneous_dense_polyphony" in dense["miss_categories"]
    assert outcomes[1]["miss_categories"] == ["fast_ornament_or_short"]
    assert outcomes[0]["miss_categories"] == ["weak_or_low_velocity"]
    assert outcomes[10]["miss_primary_category"] == "other_unclassified"


def test_evidence_windows_and_group_summary_are_aligned():
    pitch = 60
    column = pitch - 21
    times = np.arange(0.0, 2.0, 0.1, dtype=np.float64)
    note_activations = np.zeros((len(times), 88), dtype=np.float32)
    onset_activations = np.zeros((len(times), 88), dtype=np.float32)
    fundamental_energy = np.zeros((len(times), 88), dtype=np.float32)
    # Reference onset 0.20 s, window end min(0.50, 0.35) = 0.35 s.
    note_activations[2, column] = 0.75  # t = 0.20
    note_activations[3, column] = 0.25  # t = 0.30
    onset_activations[2, column] = 0.80
    fundamental_energy[2, column] = 0.40
    fundamental_energy[3, column] = 0.20
    samples = np.full(200, 0.5, dtype=np.float32)
    samples[20:35] = 1.0
    note = _note(pitch, 0.20, 0.50)

    rows = compute_note_evidence(
        [note],
        samples=samples,
        sample_rate=100,
        pitch_times=times,
        note_activations=note_activations,
        onset_activations=onset_activations,
        fundamental_energy=fundamental_energy,
        frame_threshold=0.5,
        onset_threshold=0.5,
    )
    row = rows[0]
    assert row["note_activation_peak"] == pytest.approx(0.75)
    assert row["note_activation_mean"] == pytest.approx(0.50)
    assert row["note_activation_active_frames"] == 1
    assert row["note_activation_window_frames"] == 2
    assert row["note_activation_window_status"] == "valid_window"
    assert row["note_activation_threshold_status"] == "available"
    assert row["note_activation_reaches_frame_threshold"] is True
    assert row["onset_activation_peak"] == pytest.approx(0.80)
    assert row["onset_activation_reaches_onset_threshold"] is True
    assert row["cqt_fundamental_peak"] == pytest.approx(0.40)
    assert row["cqt_fundamental_mean"] == pytest.approx(0.30)
    assert row["audio"]["window_start_s"] == pytest.approx(0.20)
    assert row["audio"]["window_end_s"] == pytest.approx(0.35)
    assert row["audio"]["rms_dbfs"] == pytest.approx(0.0, abs=0.001)

    outcome = diagnose_note_recall([note], [])["reference_notes"][0]
    summary = summarize_note_evidence(
        [outcome], rows, frame_threshold=0.5, onset_threshold=0.5
    )
    assert summary["matched"]["note_activation_peak"]["count"] == 0
    assert summary["missed"]["note_activation_peak"]["count"] == 1
    for dimension in summary["strata"].values():
        assert sum(item["reference_notes"] for item in dimension) == 1
        assert all(item["matched"] == 0 for item in dimension)
    assert summary["evidence_window_counts"]["note_activation"]["all"] == {
        "reference_notes": 1,
        "valid_window": 1,
        "fallback_outside_window": 0,
        "unavailable": 0,
    }


def test_short_note_keeps_fallback_diagnostic_but_threshold_is_unavailable():
    pitch = 60
    column = pitch - 21
    times = np.asarray([0.0, 1.0], dtype=np.float64)
    note_activations = np.zeros((len(times), 88), dtype=np.float32)
    onset_activations = np.zeros((len(times), 88), dtype=np.float32)
    fundamental_energy = np.zeros((len(times), 88), dtype=np.float32)
    # These high values are one second away from the actual short-note window.
    note_activations[0, column] = 0.95
    onset_activations[0, column] = 0.90
    fundamental_energy[0, column] = 8.0
    rows = compute_note_evidence(
        [_note(pitch, 0.20, 0.25)],
        samples=np.ones(200, dtype=np.float32),
        sample_rate=100,
        pitch_times=times,
        note_activations=note_activations,
        onset_activations=onset_activations,
        fundamental_energy=fundamental_energy,
        frame_threshold=0.5,
        onset_threshold=0.5,
    )
    row = rows[0]

    assert row["note_activation_window_status"] == "fallback_outside_window"
    assert row["note_activation_threshold_status"] == "unavailable"
    assert row["note_activation_peak"] is None
    assert row["note_activation_mean"] is None
    assert row["note_activation_active_frames"] is None
    assert row["note_activation_window_frames"] == 0
    assert row["note_activation_reaches_frame_threshold"] is None
    assert row["note_activation_window_fallback_nearest"] is True
    fallback = row["note_activation_window_fallback"]
    assert fallback["nearest_frame_index"] == 0
    assert fallback["peak"] == pytest.approx(0.95)
    assert fallback["excluded_from_threshold"] is True

    assert row["onset_activation_threshold_status"] == "unavailable"
    assert row["onset_activation_peak"] is None
    assert row["onset_activation_reaches_onset_threshold"] is None
    assert row["onset_activation_window_frames"] == 0
    assert row["onset_activation_window_fallback"]["peak"] == pytest.approx(0.90)
    assert row["cqt_fundamental_peak"] is None
    assert row["cqt_fundamental_window_status"] == "fallback_outside_window"
    assert row["cqt_fundamental_window_fallback"]["peak"] == pytest.approx(8.0)


def test_evidence_window_boundaries_are_inclusive():
    pitch = 60
    column = pitch - 21
    times = np.asarray([0.0, 0.1, 0.2, 0.3], dtype=np.float64)
    note_activations = np.zeros((len(times), 88), dtype=np.float32)
    onset_activations = np.zeros((len(times), 88), dtype=np.float32)
    fundamental_energy = np.zeros((len(times), 88), dtype=np.float32)
    note_activations[:, column] = [0.0, 0.6, 0.1, 0.7]
    onset_activations[:, column] = [0.6, 0.1, 0.8, 0.0]
    fundamental_energy[:, column] = [1.0, 2.0, 3.0, 4.0]
    row = compute_note_evidence(
        [_note(pitch, 0.10, 0.30)],
        samples=np.ones(100, dtype=np.float32),
        sample_rate=100,
        pitch_times=times,
        note_activations=note_activations,
        onset_activations=onset_activations,
        fundamental_energy=fundamental_energy,
        frame_threshold=0.5,
        onset_threshold=0.5,
        note_window_s=1.0,
        onset_window_s=0.1,
    )[0]

    assert row["note_window"] == [0.1, 0.3]
    assert row["note_activation_window_status"] == "valid_window"
    assert row["note_activation_window_frames"] == 3  # exact start and end included
    assert row["note_activation_active_frames"] == 2
    assert row["note_activation_peak"] == pytest.approx(0.7)
    assert row["note_activation_window_fallback_nearest"] is False
    assert row["onset_window"] == [0.0, 0.2]
    assert row["onset_activation_window_frames"] == 3  # exact start and end included
    assert row["onset_activation_peak"] == pytest.approx(0.8)
    assert row["cqt_window_frames"] == 3


def test_no_pitch_frames_marks_activation_threshold_unavailable():
    empty = np.zeros((0, 88), dtype=np.float32)
    row = compute_note_evidence(
        [_note(60, 0.2, 0.4)],
        samples=np.ones(100, dtype=np.float32),
        sample_rate=100,
        pitch_times=np.asarray([], dtype=np.float64),
        note_activations=empty,
        onset_activations=empty,
        fundamental_energy=empty,
        frame_threshold=0.5,
        onset_threshold=0.5,
    )[0]

    assert row["note_activation_window_status"] == "unavailable_no_pitch_frames"
    assert row["note_activation_threshold_status"] == "unavailable"
    assert row["note_activation_window_frames"] == 0
    assert row["note_activation_window_fallback"] is None
    assert row["note_activation_window_fallback_nearest"] is False
    assert row["note_activation_reaches_frame_threshold"] is None
    assert row["onset_activation_threshold_status"] == "unavailable"


def test_summary_counts_valid_fallback_and_unavailable_windows_separately():
    times = np.asarray([0.0, 0.2, 0.4, 0.6], dtype=np.float64)
    note_activations = np.zeros((len(times), 88), dtype=np.float32)
    onset_activations = np.zeros((len(times), 88), dtype=np.float32)
    fundamental_energy = np.zeros((len(times), 88), dtype=np.float32)
    # Pitch 60 has a valid window frame at t=0.20; pitch 61's fallback frame
    # at the same time is outside its actual short-note window.
    note_activations[1, 60 - 21] = 0.75
    note_activations[1, 61 - 21] = 0.95
    onset_activations[1, 60 - 21] = 0.70
    onset_activations[1, 61 - 21] = 0.99
    fundamental_energy[1, 60 - 21] = 1.0
    fundamental_energy[1, 61 - 21] = 5.0
    notes = [
        _note(60, 0.20, 0.30),
        _note(61, 0.13, 0.15),
        _note(62, 0.92, 0.96),
    ]
    common = dict(
        samples=np.ones(200, dtype=np.float32),
        sample_rate=100,
        pitch_times=times,
        note_activations=note_activations,
        onset_activations=onset_activations,
        fundamental_energy=fundamental_energy,
        frame_threshold=0.5,
        onset_threshold=0.5,
    )
    rows = compute_note_evidence(notes[:2], **common)
    empty = np.zeros((0, 88), dtype=np.float32)
    rows.extend(
        compute_note_evidence(
            notes[2:],
            samples=common["samples"],
            sample_rate=100,
            pitch_times=np.asarray([], dtype=np.float64),
            note_activations=empty,
            onset_activations=empty,
            fundamental_energy=empty,
            frame_threshold=0.5,
            onset_threshold=0.5,
        )
    )
    diagnosis = diagnose_note_recall(notes, [], decoded_notes=[])
    outcomes = diagnosis["reference_notes"]
    for outcome, row in zip(outcomes, rows):
        outcome["evidence"] = row
    summary = summarize_note_evidence(
        outcomes, rows, frame_threshold=0.5, onset_threshold=0.5
    )

    counts = summary["evidence_window_counts"]["note_activation"]
    assert counts["all"] == {
        "reference_notes": 3,
        "valid_window": 1,
        "fallback_outside_window": 1,
        "unavailable": 1,
    }
    assert counts["missed"] == counts["all"]
    assert summary["missed_activation_flags"][
        "note_activation_threshold_unavailable"
    ] == 2  # fallback row + no-pitch-frames row
    assert summary["missed_activation_flags"][
        "note_activation_window_fallback_excluded_from_threshold"
    ] == 1
    assert summary["missed_activation_flags"][
        "no_note_frame_at_or_above_frame_threshold"
    ] == 0
    assert summary["missed"]["note_activation_peak"]["count"] == 1
    assert (
        sum(
            row["reference_notes"]
            for row in summary["strata"]["note_activation_peak"]
        )
        == 1
    )

    support = _evidence_support_summary(outcomes, 0.5)
    assert support["missed_with_note_activation_threshold_unavailable"] == 2
    assert (
        support[
            "missed_with_note_activation_window_fallback_excluded_from_threshold"
        ]
        == 1
    )
    assert support["missed_with_note_activation_peak_ge_frame_threshold"] == 1
    assert (
        support[
            "missed_without_decoded_candidate_and_no_frame_activation_ge_threshold"
        ]
        == 0
    )
    assert (
        support[
            "missed_without_decoded_candidate_but_frame_activation_ge_threshold"
        ]
        == 1
    )
    breakdown = _evidence_group_breakdown(outcomes)
    assert breakdown["no_decoded_candidate_window_unavailable"]["count"] == 2
    assert breakdown["no_decoded_candidate_no_frame_activation"].get("count", 0) == 0
    assert breakdown["no_decoded_candidate_but_frame_activation"]["count"] == 1


def test_candidate_trace_identifies_short_and_same_pitch_duplicate_losses():
    config = TranscriptionConfig(
        min_note_duration_s=0.08, onset_snap_tolerance_s=0
    )
    candidates = [
        NoteEvent(60, 0.10, 0.50, confidence=0.7),
        NoteEvent(60, 0.11, 0.55, confidence=0.9),
        NoteEvent(64, 0.20, 0.25, confidence=0.9),
        NoteEvent(67, 0.20, 0.80, confidence=0.8),
    ]
    baseline = fuse_note_events(candidates, None, config, audio_duration_s=1.0)
    stages: list[dict[str, object]] = []
    traced = fuse_note_events(
        candidates,
        None,
        config,
        audio_duration_s=1.0,
        trace_stages=stages,
    )
    assert [note.to_dict() for note in traced.notes] == [
        note.to_dict() for note in baseline.notes
    ]
    assert traced.diagnostics == baseline.diagnostics

    from transcription_engine.voice_assignment import assign_voices

    voiced, _ = assign_voices(traced.notes)
    stages.append(
        {
            "stage": "voice_assignment_output",
            "notes": voiced,
            "dropped": [],
            "details": {},
        }
    )
    trace = trace_decoded_candidate_stages(candidates, stages, voiced)
    by_index = {item["candidate_index"]: item for item in trace["candidates"]}

    assert by_index[0]["status"] == "lost_before_result_notes"
    assert by_index[0]["loss_stage"] == "same_pitch_cleanup_1"
    assert (
        by_index[0]["disposition"]
        == "replaced_by_stronger_same_pitch_duplicate"
    )
    assert by_index[2]["loss_stage"] == "very_short_filtered"
    assert by_index[2]["disposition"] == "filtered_very_short"
    assert by_index[1]["status"] == "reached_result_notes"
    assert by_index[3]["status"] == "reached_result_notes"
    assert trace["summary"]["mapping_complete"] is True
    assert trace["summary"]["unknown_candidates"] == 0
    assert trace["summary"]["by_loss_stage"] == {
        "same_pitch_cleanup_1": 1,
        "very_short_filtered": 1,
    }


def test_candidate_trace_records_same_pitch_merge_direction():
    config = TranscriptionConfig(
        min_note_duration_s=0.05, onset_snap_tolerance_s=0
    )
    candidates = [
        NoteEvent(60, 0.1, 0.5, confidence=0.8, onset_strength=0.9),
        NoteEvent(
            60,
            0.51,
            0.7,
            confidence=0.4,
            onset_strength=0.2,
            flags=("frame_only",),
        ),
        NoteEvent(
            60,
            0.71,
            0.9,
            confidence=0.3,
            onset_strength=0.1,
            flags=("frame_only",),
        ),
        NoteEvent(64, 0.1, 0.5, confidence=0.8, onset_strength=0.9),
    ]
    stages: list[dict[str, object]] = []
    fused = fuse_note_events(
        candidates,
        None,
        config,
        audio_duration_s=1.0,
        trace_stages=stages,
    )
    stages.append(
        {
            "stage": "voice_assignment_output",
            "notes": list(fused.notes),
            "dropped": [],
            "details": {},
        }
    )
    trace = trace_decoded_candidate_stages(candidates, stages, fused.notes)
    by_index = {item["candidate_index"]: item for item in trace["candidates"]}

    merged = by_index[1]
    assert merged["status"] == "lost_before_result_notes"
    assert merged["loss_stage"] == "same_pitch_cleanup_1"
    assert merged["disposition"] == "merged_same_pitch_continuation"
    assert merged["related_candidate_index"] == 0
    chained_merge = by_index[2]
    assert chained_merge["disposition"] == "merged_same_pitch_continuation"
    assert chained_merge["related_candidate_index"] == 0
    assert by_index[0]["status"] == "reached_result_notes"
    assert by_index[3]["status"] == "reached_result_notes"
    reached = [
        item["result_notes_index"]
        for item in trace["candidates"]
        if item["status"] == "reached_result_notes"
    ]
    assert len(reached) == len(set(reached)) == 2


def test_candidate_trace_identifies_overtone_filter_loss():
    config = TranscriptionConfig(
        min_note_duration_s=0.05, onset_snap_tolerance_s=0
    )
    times = np.arange(0.0, 2.0, 0.01)
    energy = np.zeros((len(times), 88), dtype=np.float32)
    candidates = [
        NoteEvent(48, 0.2, 1.8),
        NoteEvent(60, 0.2, 1.0),
        NoteEvent(67, 0.2, 1.0),
        NoteEvent(72, 0.2, 1.0),
    ]
    mask = (times >= 0.2) & (times < 1.8)
    energy[mask, 48 - 21] = 1.0
    energy[mask, 60 - 21] = 0.7
    energy[mask, 67 - 21] = 0.2
    energy[mask, 72 - 21] = 0.1
    stages: list[dict[str, object]] = []
    fused = fuse_note_events(
        candidates,
        None,
        config,
        audio_duration_s=2.0,
        fundamental_energy=energy,
        energy_times=times,
        trace_stages=stages,
    )
    assert [note.pitch for note in fused.notes] == [48, 60]
    trace = trace_decoded_candidate_stages(candidates, stages, fused.notes)
    by_index = {item["candidate_index"]: item for item in trace["candidates"]}

    assert by_index[2]["loss_stage"] == "overtone_filtered"
    assert by_index[2]["disposition"] == "filtered_overtone"
    assert by_index[2]["related_candidate_index"] == 0
    assert by_index[3]["loss_stage"] == "overtone_filtered"
    assert by_index[3]["disposition"] == "filtered_overtone"
    assert by_index[0]["status"] == "reached_result_notes"
    assert by_index[1]["status"] == "reached_result_notes"


def test_candidate_trace_keeps_unknown_when_cleanup_branch_cannot_be_resolved():
    first = NoteEvent(60, 0.1, 0.3)
    second = NoteEvent(64, 0.1, 0.3)
    stages = [
        {"stage": "decoded_candidates", "notes": [first, second]},
        {
            "stage": "same_pitch_cleanup_1",
            "notes": [first],
            "dropped": [],
        },
    ]
    trace = trace_decoded_candidate_stages([first, second], stages, [first])
    lost = [
        item
        for item in trace["candidates"]
        if item["status"] == "lost_before_result_notes"
    ]
    assert len(lost) == 1
    assert lost[0]["loss_stage"] == "same_pitch_cleanup_1"
    assert lost[0]["disposition"] == "unknown"
    assert lost[0]["unknown"] is True
    assert trace["summary"]["unknown_candidates"] == 1

    voice_stages = [
        {"stage": "decoded_candidates", "notes": [first, second]},
        {
            "stage": "voice_assignment_output",
            "notes": [first],
            "dropped": [],
        },
    ]
    voice_trace = trace_decoded_candidate_stages(
        [first, second], voice_stages, [first]
    )
    voice_lost = [
        item
        for item in voice_trace["candidates"]
        if item["status"] == "lost_before_result_notes"
    ]
    assert len(voice_lost) == 1
    assert voice_lost[0]["loss_stage"] == "voice_assignment_output"
    assert voice_lost[0]["disposition"] == "voice_assignment_unassigned"


def test_committed_real_piano_recall_diagnostics_evidence_is_consistent(
    project_root,
):
    diagnostics_path = (
        project_root / "docs" / "benchmarks" / "piano_recall_diagnostics.json"
    )
    report_path = (
        project_root
        / "docs"
        / "benchmarks"
        / "piano_recall_diagnostics_report.md"
    )
    data = json.loads(diagnostics_path.read_text(encoding="utf-8"))

    assert data["report_type"] == "piano_recall_diagnostics"
    assert data["diagnostic_version"] == 2
    assert data["data_kind"] == "real_piano_recordings"
    assert data["aggregate"]["fixture_count"] == 3
    assert len(data["fixtures"]) == 3
    assert data["baseline_comparison"]["matches_committed_baseline"] is True
    assert data["baseline_comparison"]["max_abs_difference_mode_means"] == 0.0

    aggregate = data["aggregate"]
    assert (
        aggregate["matched_notes"] + aggregate["missed_reference_notes"]
        == aggregate["reference_notes"]
    )
    assert (
        aggregate["matched_notes"] + aggregate["extra_estimated_notes"]
        == aggregate["estimated_notes"]
    )
    assert sum(aggregate["miss_primary_category_counts"].values()) == aggregate[
        "missed_reference_notes"
    ]
    assert sum(aggregate["miss_hypothesis_counts"].values()) == aggregate[
        "missed_reference_notes"
    ]
    trace_summary = aggregate["decoded_candidate_trace_summary"]
    assert trace_summary["all_decoded_candidates"]["total_candidates"] == 1451
    assert trace_summary["all_decoded_candidates"]["reached_result_notes"] == 1370
    assert trace_summary["all_decoded_candidates"]["lost_before_result_notes"] == 81
    assert trace_summary["all_decoded_candidates"]["unknown_candidates"] == 0
    missed_trace = trace_summary["missed_reference_decoded_candidates"]
    assert missed_trace["count"] == 35
    assert missed_trace["lost_before_result_notes"] == 24
    assert missed_trace["reached_result_notes_but_unmatched"] == 11
    assert missed_trace["reached_result_notes_onset_outside_official_tolerance"] == 11
    assert missed_trace["unknown_candidates"] == 0
    assert missed_trace["by_loss_stage"] == {
        "overtone_filtered": 1,
        "same_pitch_cleanup_1": 14,
        "same_pitch_cleanup_2": 9,
    }
    assert missed_trace["reached_result_notes_onset_abs_error_ms"]["min"] > 50.0
    assert missed_trace["reached_result_notes_onset_abs_error_ms"]["max"] < 80.0
    support = aggregate["evidence_support_counts"]
    assert support["missed_with_note_activation_threshold_unavailable"] == 7
    assert (
        support[
            "missed_with_note_activation_window_fallback_excluded_from_threshold"
        ]
        == 7
    )
    assert (
        support[
            "missed_without_decoded_candidate_and_no_frame_activation_ge_threshold"
        ]
        == 1460
    )
    assert (
        support[
            "missed_without_decoded_candidate_but_frame_activation_ge_threshold"
        ]
        == 280
    )
    assert aggregate["evidence_group_breakdown"][
        "no_decoded_candidate_window_unavailable"
    ]["count"] == 7
    assert all(
        item.get("count", 0) >= 0
        for item in aggregate["evidence_group_breakdown"].values()
    )
    assert (
        sum(
            item.get("count", 0)
            for item in aggregate["evidence_group_breakdown"].values()
        )
        == aggregate["missed_reference_notes"]
    )
    stage_flow = {item["stage"]: item for item in trace_summary["stage_flow"]}
    assert stage_flow["decoded_candidates"]["output_notes"] == 1451
    assert stage_flow["same_pitch_cleanup_1"]["lost_candidates"] == 50
    assert stage_flow["overtone_filtered"]["lost_candidates"] == 2
    assert stage_flow["same_pitch_cleanup_2"]["lost_candidates"] == 29
    assert stage_flow["voice_assignment_output"]["lost_candidates"] == 0
    assert stage_flow["fusion_output"]["output_notes"] == 1370
    assert stage_flow["voice_assignment_output"]["output_notes"] == 1370

    total_ref = total_est = total_matched = total_missed = total_extra = 0
    fallback_rows = 0
    missing_candidate_traces = 0
    for fixture in data["fixtures"]:
        diag = fixture["recall_diagnostics"]
        summary = diag["summary"]
        assert summary["count_identity"]["matched_plus_missed_equals_reference"]
        assert summary["count_identity"]["matched_plus_extra_equals_estimated"]
        assert summary["count_identity"]["reference_indices_are_one_to_one"]
        assert sum(summary["miss_primary_category_counts"].values()) == summary[
            "missed_reference_notes"
        ]
        assert diag["decoded_candidate_replay"]["count_matches_pipeline_diagnostics"]
        assert diag["decoded_candidate_replay"][
            "replay_matches_pipeline_candidates_one_to_one"
        ]
        candidate_trace = diag["decoded_candidate_trace"]
        assert candidate_trace["summary"]["mapping_complete"] is True
        assert candidate_trace["summary"]["result_notes_match_trace_endpoint"] is True
        assert candidate_trace["summary"]["unknown_candidates"] == 0
        assert candidate_trace["stage_order"][0] == "decoded_candidates"
        assert candidate_trace["stage_order"][-1] == "voice_assignment_output"
        assert [
            item["candidate_index"] for item in candidate_trace["candidates"]
        ] == list(range(len(candidate_trace["candidates"])))
        reached_indices = [
            item["result_notes_index"]
            for item in candidate_trace["candidates"]
            if item["status"] == "reached_result_notes"
        ]
        assert len(reached_indices) == len(set(reached_indices))
        assert sum(
            1
            for item in candidate_trace["candidates"]
            if item["status"] == "lost_before_result_notes"
        ) == candidate_trace["summary"]["lost_before_result_notes"]
        total_ref += summary["reference_notes"]
        total_est += summary["estimated_notes"]
        total_matched += summary["matched_notes"]
        total_missed += summary["missed_reference_notes"]
        total_extra += summary["extra_estimated_notes"]

        outcomes = diag["reference_notes"]
        estimates = diag["estimated_notes"]
        assert len(outcomes) == summary["reference_notes"]
        assert len(estimates) == summary["estimated_notes"]
        matched = [item for item in outcomes if item["status"] == "matched"]
        missed = [item for item in outcomes if item["status"] == "missed"]
        assert len(matched) == summary["matched_notes"]
        assert len(missed) == summary["missed_reference_notes"]
        matched_estimate_indices = [
            item["matched_estimate_index"] for item in matched
        ]
        assert len(set(matched_estimate_indices)) == len(matched)
        estimates_by_index = {item["estimated_index"]: item for item in estimates}
        for item in matched:
            estimate = estimates_by_index[item["matched_estimate_index"]]
            assert estimate["status"] == "matched"
            assert estimate["matched_reference_index"] == item["reference_index"]
        for item in missed:
            assert item["matched_estimate_index"] is None
            assert item["miss_primary_category"] in PRIMARY_CATEGORIES
            assert "evidence" in item
            evidence = item["evidence"]
            assert "audio" in evidence
            assert evidence["audio"]["rms_dbfs"] is not None
            if evidence["note_activation_window_status"] == "fallback_outside_window":
                fallback_rows += 1
                assert evidence["note_activation_threshold_status"] == "unavailable"
                assert evidence["note_activation_peak"] is None
                assert evidence["note_activation_mean"] is None
                assert evidence["note_activation_active_frames"] is None
                assert evidence["note_activation_window_frames"] == 0
                assert evidence["note_activation_reaches_frame_threshold"] is None
                assert evidence["note_activation_window_fallback_nearest"] is True
                fallback = evidence["note_activation_window_fallback"]
                assert fallback["excluded_from_threshold"] is True
                assert fallback["nearest_frame_index"] >= 0
                assert fallback["peak"] is not None
                assert evidence["cqt_fundamental_window_status"] == (
                    "fallback_outside_window"
                )
                assert evidence["cqt_fundamental_peak"] is None
            else:
                assert evidence["note_activation_window_status"] == "valid_window"
                assert evidence["note_activation_threshold_status"] == "available"
                assert evidence["note_activation_peak"] is not None
                assert evidence["cqt_fundamental_peak"] is not None
            assert evidence["onset_activation_peak"] is not None
            assert evidence["onset_activation_window_status"] == "valid_window"
            assert evidence["onset_activation_threshold_status"] == "available"
            if item.get("decoded_candidate_outcome") == (
                "decoded_candidate_not_matched_in_raw_output"
            ):
                assert "decoded_candidate_trace" in item
                assert item["decoded_candidate_trace"]["candidate_index"] == (
                    item["basic_pitch_decoded_candidate"]["decoded_candidate_index"]
                )
                if (
                    item["decoded_candidate_trace"]["status"]
                    == "reached_result_notes"
                ):
                    assert (
                        item["decoded_candidate_trace"]["within_official_onset_tolerance"]
                        is False
                    )
                else:
                    assert item["decoded_candidate_trace"]["loss_stage"] is not None
                    assert item["decoded_candidate_trace"]["unknown"] is False
                    if (
                        item["decoded_candidate_trace"]["disposition"]
                        == "merged_same_pitch_continuation"
                    ):
                        assert (
                            item["decoded_candidate_trace"]["related_candidate_index"]
                            is not None
                        )
            else:
                missing_candidate_traces += 1
        assert sum(
            1 for item in estimates if item["status"] == "extra"
        ) == summary["extra_estimated_notes"]

    assert total_ref == aggregate["reference_notes"]
    assert total_est == aggregate["estimated_notes"]
    assert total_matched == aggregate["matched_notes"]
    assert total_missed == aggregate["missed_reference_notes"]
    assert total_extra == aggregate["extra_estimated_notes"]
    assert fallback_rows == 7
    assert missing_candidate_traces == aggregate["missed_reference_notes"] - 35

    report = report_path.read_text(encoding="utf-8")
    assert render_piano_recall_diagnostics(data) == report
    assert "## 5. 证据支持与待调查" in report
    assert "docs/benchmarks/piano_recall_diagnostics.json" in report
    assert "待调查" in report and "不单独证明原因" in report
    assert "### 窗口有效性" in report
    assert "fallback_outside_window" in report
    assert "阈值 `unavailable`" in report
    assert "### 解码候选阶段追踪（终点：`result.notes`）" in report
    assert "**24** 条确实在 `result.notes` 前消失" in report
    assert "**11** 条在 `result.notes` 中仍能找到对应的一对一候选" in report
    assert "不把其后的 cleanup 副本或 MIDI 导出列为损失阶段" in report
