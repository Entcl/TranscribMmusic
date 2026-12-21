from __future__ import annotations

import json

import numpy as np
import pytest

from transcription_engine.evaluation import evaluate_transcription
from transcription_engine.models import NoteEvent
from transcription_engine.piano_recall_diagnostics import (
    PRIMARY_CATEGORIES,
    compute_note_evidence,
    diagnose_note_recall,
    render_piano_recall_diagnostics,
    summarize_note_evidence,
)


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

    total_ref = total_est = total_matched = total_missed = total_extra = 0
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
            assert evidence["note_activation_peak"] is not None
            assert evidence["onset_activation_peak"] is not None
            assert evidence["cqt_fundamental_peak"] is not None
        assert sum(
            1 for item in estimates if item["status"] == "extra"
        ) == summary["extra_estimated_notes"]

    assert total_ref == aggregate["reference_notes"]
    assert total_est == aggregate["estimated_notes"]
    assert total_matched == aggregate["matched_notes"]
    assert total_missed == aggregate["missed_reference_notes"]
    assert total_extra == aggregate["extra_estimated_notes"]

    report = report_path.read_text(encoding="utf-8")
    assert render_piano_recall_diagnostics(data) == report
    assert "## 5. 证据支持与待调查" in report
    assert "docs/benchmarks/piano_recall_diagnostics.json" in report
    assert "待调查" in report and "不单独证明原因" in report
