from __future__ import annotations

import numpy as np
import pytest

from transcription_engine.benchmark import (
    benchmark_guitarset_fixtures,
    benchmark_synthetic_cases,
)
from transcription_engine.config import TranscriptionConfig
from transcription_engine.evaluation import evaluate_transcription
from transcription_engine.models import NoteEvent
from transcription_engine.reference_data import (
    available_guitarset_fixtures,
    load_guitarset_fixture,
)
from transcription_engine.synthetic import build_synthetic_suite


def test_evaluation_perfect_and_tolerant_matching():
    reference = [
        NoteEvent(60, 0.10, 0.50),
        NoteEvent(64, 0.60, 1.00),
    ]
    estimate = [
        NoteEvent(60, 0.12, 0.50),
        NoteEvent(64, 0.62, 1.00),
    ]
    metrics = evaluate_transcription(reference, estimate)
    assert metrics["note_precision"] == 1.0
    assert metrics["note_recall"] == 1.0
    assert metrics["note_f1"] == 1.0
    assert metrics["onset_error_ms_mean"] == pytest.approx(20.0, abs=0.01)
    assert metrics["offset_error_ms_mean"] == 0.0
    assert metrics["pitch_accuracy"] >= 0.94


def test_evaluation_counts_extra_missing_and_offset_error():
    reference = [
        NoteEvent(60, 0.10, 0.50),
        NoteEvent(64, 0.60, 1.00),
    ]
    estimate = [
        NoteEvent(60, 0.11, 0.60),
        NoteEvent(67, 0.60, 1.00),
    ]
    metrics = evaluate_transcription(reference, estimate)
    assert metrics["matched_notes"] == 1
    assert metrics["note_precision"] == 0.5
    assert metrics["note_recall"] == 0.5
    assert metrics["note_f1"] == 0.5
    assert metrics["offset_error_ms_mean"] == pytest.approx(100.0)
    no_match = evaluate_transcription(
        [NoteEvent(60, 0.10, 0.50)],
        [NoteEvent(60, 0.17, 0.50)],
        onset_tolerance_s=0.05,
    )
    assert no_match["note_f1"] == 0.0
    assert no_match["onset_error_ms_mean"] is None


def test_evaluation_beat_f1_is_tolerance_one_to_one():
    reference = [0.0, 0.5, 1.0]
    estimate = [0.02, 0.52, 1.03, 2.0]
    metrics = evaluate_transcription(
        [],
        [],
        reference_beats=reference,
        estimated_beats=estimate,
        beat_tolerance_s=0.07,
    )
    assert metrics["beat_matched"] == 3
    assert metrics["beat_recall"] == 1.0
    assert metrics["beat_precision"] == 0.75
    assert metrics["beat_f1"] == pytest.approx(6 / 7)


def test_synthetic_suite_covers_required_categories_and_is_valid():
    cases = build_synthetic_suite()
    assert len(cases) == 11
    assert {
        "single_melody",
        "piano_chords",
        "bass_with_chords",
        "polyphonic_counterpoint",
        "fast_notes",
        "syncopation",
        "triplets",
        "tempo_ramp",
        "reverb_sustain",
        "mixed_instruments",
    } <= {case.name for case in cases}
    for case in cases:
        assert len(case.audio) == pytest.approx(case.duration_s * case.sample_rate, abs=1)
        assert np.isfinite(case.audio).all()
        assert float(np.max(np.abs(case.audio))) <= 0.91
        assert case.notes
        assert len(case.beat_times) >= 2
        for note in case.notes:
            assert 0 <= note.pitch <= 127
            assert note.start < note.end
            assert note.end <= case.duration_s + 1e-6
        if case.name == "tempo_ramp":
            intervals = np.diff(case.beat_times)
            assert intervals[-1] < intervals[0] * 0.8
        if case.name == "reverb_sustain":
            assert case.metadata["ground_truth"] == "synthetic_additive"


def test_real_guitarset_fixture_loader_uses_labels_and_attribution():
    assert set(available_guitarset_fixtures()) == {"guitarset_solo", "guitarset_comp"}
    solo = load_guitarset_fixture("guitarset_solo")
    comp = load_guitarset_fixture("guitarset_comp")
    assert len(solo.notes) == 79
    assert len(comp.notes) == 199
    assert len(solo.beat_times) == 64
    assert len(comp.beat_times) == 64
    assert solo.license == "CC BY 4.0"
    assert "Zenodo" in solo.attribution
    assert all(0 <= note.pitch <= 127 for note in comp.notes)
    assert any(note.pitch < 47 for note in comp.notes)


def test_unknown_real_fixture_name_raises_instead_of_empty_report(tmp_path):
    with pytest.raises(ValueError, match="Unknown or unavailable"):
        benchmark_guitarset_fixtures(tmp_path / "real", names=["not-a-fixture"])


@pytest.mark.benchmark
def test_full_synthetic_benchmark_meets_regression_gate(tmp_path):
    report = benchmark_synthetic_cases(
        tmp_path / "synthetic", base_config=TranscriptionConfig()
    )
    assert report["case_count"] == 11
    summary = report["summary"]
    assert summary["note_f1"]["mean"] >= 0.95
    assert summary["note_recall"]["mean"] >= 0.95
    assert summary["note_precision"]["mean"] >= 0.95
    assert summary["beat_f1"]["mean"] >= 0.94
    assert summary["onset_error_ms_mean"]["mean"] <= 20.0
    assert min(item["metrics"]["note_f1"] for item in report["cases"]) >= 0.90
    assert (tmp_path / "synthetic" / "benchmark_report.md").is_file()
    assert (tmp_path / "synthetic" / "benchmark_results.json").is_file()


@pytest.mark.real_audio
def test_real_guitarset_benchmark_meets_regression_gate(tmp_path):
    report = benchmark_guitarset_fixtures(
        tmp_path / "real", config=TranscriptionConfig()
    )
    assert len(report["fixtures"]) == 2
    by_name = {item["fixture"]["name"]: item for item in report["fixtures"]}
    assert by_name["guitarset_solo"]["metrics"]["note_f1"] >= 0.82
    assert by_name["guitarset_comp"]["metrics"]["note_f1"] >= 0.72
    assert by_name["guitarset_solo"]["metrics"]["beat_f1"] >= 0.55
    assert by_name["guitarset_comp"]["metrics"]["beat_f1"] >= 0.45
    assert (tmp_path / "real" / "real_guitarset_report.md").is_file()
