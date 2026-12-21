from __future__ import annotations

import json
from pathlib import Path


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_committed_third_stage_evidence_matches_documented_results(project_root):
    benchmarks = project_root / "docs" / "benchmarks"
    synthetic = _load(benchmarks / "piano_synthetic_results.json")
    real = _load(benchmarks / "piano_real_results.json")
    assert synthetic["data_kind"] == "synthetic"
    assert real["data_kind"] == "real_piano_recordings"
    assert "real" not in synthetic and "synthetic" not in real
    assert synthetic["case_count"] == 10 and len(synthetic["cases"]) == 10
    assert real["fixture_count"] == 3 and len(real["fixtures"]) == 3

    doc = (project_root / "docs" / "transcription_engine.md").read_text(
        encoding="utf-8"
    )
    groups = (
        ("合成 10 类", synthetic["summary"]["mode_metrics"]),
        ("真实 3 段（MAESTRO/ASAP）", real["summary"]["mode_metrics"]),
    )
    mode_labels = {"off": "off", "light": "light（默认）", "medium": "medium"}
    for group_label, mode_metrics in groups:
        for mode in ("off", "light", "medium"):
            metrics = mode_metrics[mode]
            row = (
                f"| {group_label} | {mode_labels[mode]} | "
                f"{metrics['note_precision']['mean']:.3f} | "
                f"{metrics['note_recall']['mean']:.3f} | "
                f"{metrics['note_f1']['mean']:.3f} | "
                f"{metrics['onset_error_ms_mean']['mean']:.1f} | "
                f"{metrics['offset_error_ms_mean']['mean']:.1f} | "
                f"{metrics['beat_f1']['mean']:.3f} |"
            )
            assert row in doc

    synthetic_safety = synthetic["summary"]["cleanup_safety_totals"]
    real_safety = real["summary"]["cleanup_safety_totals"]
    assert synthetic_safety["light"]["removed_count_total"] == 0
    assert synthetic_safety["medium"]["removed_count_total"] == 0
    assert real_safety["light"]["removed_true_matched_total"] == 1
    assert real_safety["medium"]["removed_true_matched_total"] == 3
    assert real_safety["light"]["all_surviving_notes_keep_exact_raw_timing_and_voice"]
    assert real_safety["medium"]["all_surviving_notes_keep_exact_raw_timing_and_voice"]

    report = (benchmarks / "piano_regression_report.md").read_text(encoding="utf-8")
    assert "train 1 段、validation 2 段" in report
    assert "不是独立的 held-out test split" in report
    assert "识别模式=高精度（Basic Pitch ONNX）" in report


def test_committed_ab_example_matches_documented_three_mode_counts(project_root):
    example = _load(
        project_root
        / "docs"
        / "benchmarks"
        / "cleanup_ab_piano_256s_example.json"
    )
    assert example["report_type"] == "cleanup_ab_comparison"
    assert example["raw_equals_off"] is True
    assert {
        mode: example["modes"][mode]["stats"]["note_count"]
        for mode in ("off", "light", "medium")
    } == {"off": 637, "light": 636, "medium": 633}
    assert {
        mode: example["modes"][mode]["removed_count"]
        for mode in ("off", "light", "medium")
    } == {"off": 0, "light": 1, "medium": 4}
    for mode in ("light", "medium"):
        filtered = example["modes"][mode]["filtered_notes"]
        assert len(filtered) == example["modes"][mode]["removed_count"]
        for item in filtered:
            assert item["removed"] is True
            assert item["audition_clip"]["file"].startswith("clips/")


def test_validation_report_is_linked_from_readme(project_root):
    report = project_root / "docs" / "third_stage_validation.md"
    assert report.is_file()
    readme = (project_root / "README.md").read_text(encoding="utf-8")
    assert "docs/third_stage_validation.md" in readme
