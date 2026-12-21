from __future__ import annotations

import copy
import json
import shutil

import mido
import numpy as np
import pytest
import soundfile as sf

from transcription_engine import TranscriptionConfig
from transcription_engine.midi_io import read_midi_file
from transcription_engine.piano_suite import (
    PIANO_REQUIRED_CATEGORIES,
    available_real_piano_fixtures,
    build_piano_case,
    build_piano_suite,
    load_real_piano_fixture,
    reference_descriptors,
    render_piano_markdown,
    run_piano_regression,
    write_ground_truth_midi,
    write_ground_truth_midi_with_labels,
)


def test_piano_synthetic_suite_covers_all_required_categories():
    cases = build_piano_suite()
    assert len(cases) == 10
    assert set(case.name for case in cases) == set(PIANO_REQUIRED_CATEGORIES)
    assert {case.title for case in cases} == set(PIANO_REQUIRED_CATEGORIES.values())
    by_name = {case.name: case for case in cases}
    for case in cases:
        assert case.metadata["ground_truth"] == "synthetic_additive_piano"
        assert len(case.audio) == pytest.approx(case.duration_s * case.sample_rate, abs=1)
        assert np.isfinite(case.audio).all()
        assert 0.10 < float(np.max(np.abs(case.audio))) <= 0.91
        assert case.notes
        assert len(case.beat_times) >= 2
        assert np.all(np.diff(case.beat_times) > 0)
        for note in case.notes:
            assert 0 <= note.pitch <= 127
            assert note.start < note.end
            assert note.end <= case.duration_s + 1e-6

    melody = by_name["single_melody"]
    assert reference_descriptors(melody.notes, melody.beat_times)["max_polyphony"] == 1
    chords = by_name["block_chords"]
    chord_desc = reference_descriptors(chords.notes, chords.beat_times)
    assert chord_desc["max_polyphony"] >= 4
    assert chord_desc["simultaneous_onset_groups_ge3"] >= 6
    # Simultaneous chord notes are one onset, not a sequence of fast onsets.
    assert chord_desc["fast_onset_interval_count_le_80ms"] == 0
    assert chord_desc["simultaneous_onset_groups_ge3"] == 8
    arpeggio = by_name["arpeggios"]
    # Arpeggio notes sound one after another, with a clear ascending/descending contour.
    assert reference_descriptors(arpeggio.notes, arpeggio.beat_times)["max_polyphony"] == 1
    arpeggio_starts = sorted(arpeggio.notes, key=lambda n: n.start)
    assert arpeggio_starts[0].pitch < arpeggio_starts[3].pitch
    dense = by_name["dense_polyphony"]
    assert reference_descriptors(dense.notes, dense.beat_times)["max_polyphony"] >= 5

    soft = by_name["soft_notes"]
    soft_notes = [note for note in soft.notes if note.velocity <= 40]
    assert len(soft_notes) == 6
    assert max(note.velocity for note in soft.notes) >= 88
    assert soft.metadata["soft_note_count"] == 6

    ornaments = by_name["fast_ornaments"]
    flagged = [note for note in ornaments.notes if "ornament" in note.flags]
    assert len(flagged) >= 10
    assert ornaments.metadata["ornament_note_count"] == len(flagged)
    assert all(0.05 <= note.duration <= 0.08 for note in flagged)
    assert any(note.duration >= 0.2 for note in ornaments.notes)
    ornament_desc = reference_descriptors(ornaments.notes, ornaments.beat_times)
    assert ornament_desc["fast_onset_interval_count_le_80ms"] >= 10
    assert ornament_desc["simultaneous_onset_groups_ge3"] == 0

    pedal = by_name["sustain_pedal"]
    assert len(pedal.pedal_events) == 8
    assert [value for _time, value in pedal.pedal_events] == [127, 0, 127, 0, 127, 0, 127, 0]
    assert all(note.duration == pytest.approx(0.22) for note in pedal.notes)

    overlap = by_name["long_overlap"]
    assert max(note.duration for note in overlap.notes) > 4.0
    melody_voice = sorted(
        (note for note in overlap.notes if note.voice == 0), key=lambda n: n.start
    )
    assert any(
        following.start < previous.end
        for previous, following in zip(melody_voice, melody_voice[1:])
    )

    dynamics = by_name["dynamics"]
    velocities = [note.velocity for note in dynamics.notes]
    assert min(velocities) <= 30 and max(velocities) >= 110
    assert velocities.index(max(velocities)) > velocities.index(min(velocities))

    irregular = by_name["irregular_rhythm"]
    intervals = np.diff(irregular.beat_times)
    assert float(np.std(intervals) / np.mean(intervals)) > 0.12
    assert float(intervals.max() / intervals.min()) > 1.4
    assert any(
        abs(note.start - float(irregular.beat_times[0])) > 0.01
        and all(abs(note.start - float(beat)) > 0.02 for beat in irregular.beat_times)
        for note in irregular.notes
        if note.voice == 1
    )


def test_piano_ground_truth_midi_annotation_roundtrip(tmp_path):
    for case in build_piano_suite():
        path = write_ground_truth_midi(case, tmp_path / f"{case.name}.mid")
        midi = mido.MidiFile(str(path))
        assert midi.type == 1 and midi.ticks_per_beat == 480
        assert any(msg.type == "set_tempo" for track in midi.tracks for msg in track)
        assert any(msg.type == "program_change" for track in midi.tracks for msg in track)
        readback = read_midi_file(path)
        assert readback.unresolved_note_ons == 0
        assert len(readback.notes) == len(case.notes)
        expected = sorted(case.notes, key=lambda n: (n.start, n.pitch, n.end))
        got = sorted(readback.notes, key=lambda n: (n.start, n.pitch, n.end))
        for a, b in zip(got, expected):
            assert a.pitch == b.pitch
            assert a.velocity == b.velocity
            assert a.start == pytest.approx(b.start, abs=0.0011)
            assert a.end == pytest.approx(b.end, abs=0.0011)
        assert len(readback.pedal_events) == len(case.pedal_events)
        for got_event, (time_s, value) in zip(readback.pedal_events, case.pedal_events):
            assert got_event["value"] == value
            assert got_event["time_s"] == pytest.approx(time_s, abs=0.0011)
        if case.name == "sustain_pedal":
            assert len(readback.pedal_events) == 8
            assert [event["value"] for event in readback.pedal_events] == [127, 0, 127, 0, 127, 0, 127, 0]
    out = write_ground_truth_midi_with_labels(build_piano_case("single_melody"), tmp_path / "labels")
    assert open(out["midi"], "rb").read(4) == b"MThd"
    labels = json.loads(open(out["labels"], encoding="utf-8").read())
    assert labels["synthetic_ground_truth"] is True
    assert labels["case"] == "single_melody" and len(labels["notes"]) == 12


def test_committed_synthetic_standard_midi_annotations_match_generator(project_root, tmp_path):
    root = project_root / "benchmark_data" / "piano" / "synthetic"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] is True and manifest["real_audio"] is False
    assert len(manifest["cases"]) == 10
    for case in build_piano_suite():
        generated = write_ground_truth_midi(case, tmp_path / f"{case.name}.mid")
        committed = root / f"{case.name}.mid"
        assert committed.is_file()
        assert committed.read_bytes() == open(generated, "rb").read()
        row = next(item for item in manifest["cases"] if item["case"] == case.name)
        assert row["note_count"] == len(case.notes)
        assert row["pedal_event_count"] == len(case.pedal_events)
        assert (root / row["labels_file"]).is_file()


def test_real_piano_fixtures_are_labelled_real_recordings_with_separate_provenance():
    names = available_real_piano_fixtures()
    assert names == [
        "maestro_liszt_transcendental_etude_no1",
        "maestro_chopin_etude_op10_no2",
        "maestro_schubert_moment_musical_no3",
    ]
    expected_counts = {
        "maestro_liszt_transcendental_etude_no1": (629, 92),
        "maestro_chopin_etude_op10_no2": (1391, 193),
        "maestro_schubert_moment_musical_no3": (1034, 155),
    }
    splits = set()
    for name in names:
        fixture = load_real_piano_fixture(name)
        splits.add(fixture.metadata["maestro_split"])
        note_count, beat_count = expected_counts[name]
        assert len(fixture.notes) == note_count
        assert len(fixture.beat_times) == beat_count
        assert len(fixture.downbeat_times) >= 1
        assert len(fixture.pedal_events) >= 500
        assert fixture.license == "CC BY-NC-SA 4.0"
        assert "MAESTRO" in fixture.attribution and "ASAP" in fixture.attribution
        assert fixture.metadata["midi_unresolved_note_ons"] == 0
        assert fixture.metadata["maestro_split"] in {"train", "validation", "test"}
        assert fixture.metadata["original_audio_sha256"] and fixture.metadata["midi_sha256"]
        assert fixture.metadata["audio_sha256_verified"] is True
        assert fixture.metadata["midi_sha256_verified"] is True
        info = sf.info(fixture.audio_path)
        assert info.samplerate == 22050 and info.channels == 1 and info.subtype == "PCM_16"
        assert info.duration == pytest.approx(fixture.duration_s, abs=0.01)
        assert fixture.duration_s > 45.0
        assert all(0 <= note.pitch <= 127 for note in fixture.notes)
        descriptors = reference_descriptors(
            fixture.notes, fixture.beat_times, fixture.pedal_events
        )
        assert descriptors["max_polyphony"] >= 5
        assert descriptors["pedal_event_count"] == len(fixture.pedal_events)
        assert descriptors["soft_note_count_velocity_le_40"] >= 1
        assert descriptors["fast_onset_interval_count_le_80ms"] >= 100
        assert descriptors["simultaneous_onset_groups_ge3"] >= 10
        # Real fixtures are never marked as synthetic ground truth.
        assert not hasattr(fixture, "config_overrides")
    # The bundled set is a regression fixture, not an independent held-out split.
    assert splits == {"train", "validation"}


def test_unknown_real_piano_fixture_raises_instead_of_empty_report(tmp_path):
    with pytest.raises(ValueError, match="Unknown or unavailable"):
        run_piano_regression(tmp_path / "real", suite="real", fixture_names=["no-such-fixture"])
    with pytest.raises(ValueError, match="Unknown piano synthetic"):
        run_piano_regression(tmp_path / "syn", suite="synthetic", case_names=["no-such-case"])


def test_real_piano_fixture_content_hash_is_verified(project_root, tmp_path):
    source = project_root / "benchmark_data" / "piano" / "real"
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    row = next(
        item
        for item in manifest["fixtures"]
        if item["name"] == "maestro_liszt_transcendental_etude_no1"
    )
    root = tmp_path / "real"
    root.mkdir()
    shutil.copyfile(source / row["audio_file"], root / row["audio_file"])
    shutil.copyfile(source / row["midi_file"], root / row["midi_file"])
    (root / "manifest.json").write_text(
        json.dumps({"fixtures": [row]}), encoding="utf-8"
    )
    fixture = load_real_piano_fixture(row["name"], root=root)
    assert fixture.metadata["audio_sha256_verified"] is True
    assert fixture.metadata["midi_sha256_verified"] is True

    midi_path = root / row["midi_file"]
    data = bytearray(midi_path.read_bytes())
    data[-1] ^= 1
    midi_path.write_bytes(data)
    with pytest.raises(ValueError, match="MIDI SHA256 mismatch"):
        load_real_piano_fixture(row["name"], root=root)

    (root / row["midi_file"]).unlink()
    assert available_real_piano_fixtures(root) == []


def test_piano_synthetic_empty_selection_raises_clear_error(tmp_path):
    with pytest.raises(ValueError, match="No synthetic piano cases selected"):
        run_piano_regression(tmp_path / "empty", suite="synthetic", case_names=[])


def test_piano_markdown_reports_actual_config_instead_of_hardcoded_defaults(
    project_root,
):
    saved = json.loads(
        (project_root / "docs" / "benchmarks" / "piano_synthetic_results.json").read_text(
            encoding="utf-8"
        )
    )
    group = copy.deepcopy(saved)
    group["case_count"] = 2
    group["cases"] = group["cases"][:2]
    for case in group["cases"]:
        case["config"].update(
            mode="fast",
            pitch_confidence_threshold=0.7,
            min_note_duration_s=0.03,
            quantization="off",
            cleanup_mode="medium",
            device="cpu",
        )
    report = {
        "created_at": saved["created_at"],
        "engine_version": saved["engine_version"],
        "platform": saved["platform"],
        "synthetic": group,
        "real": None,
    }
    markdown = render_piano_markdown(report)
    assert "合成钢琴测试集（2 类" in markdown
    assert "识别模式=快速（内置 CQT 谐波 KL-NMF）" in markdown
    assert "音高阈值=0.7" in markdown
    assert "最短音符=30 ms" in markdown
    assert "默认阈值 0.50" not in markdown


@pytest.mark.benchmark
@pytest.mark.model
def test_piano_synthetic_regression_gate_and_cleanup_safety(tmp_path):
    report = run_piano_regression(
        tmp_path / "piano_syn",
        suite="synthetic",
        base_config=TranscriptionConfig(),
    )
    assert report["real"] is None
    group = report["synthetic"]
    assert group["data_kind"] == "synthetic"
    assert group["case_count"] == 10
    by_name = {case["name"]: case for case in group["cases"]}
    assert set(by_name) == set(PIANO_REQUIRED_CATEGORIES)
    assert all(case["synthetic_ground_truth"] is True for case in group["cases"])
    assert all(case["real_audio"] is False for case in group["cases"])
    summary_off = group["summary"]["mode_metrics"]["off"]
    assert summary_off["note_precision"]["mean"] >= 0.96
    assert summary_off["note_recall"]["mean"] >= 0.95
    assert summary_off["note_f1"]["mean"] >= 0.95
    assert summary_off["beat_f1"]["mean"] >= 0.80
    for case in group["cases"]:
        metrics = case["metrics_by_mode"]["off"]
        for key in (
            "note_precision",
            "note_recall",
            "note_f1",
            "onset_error_ms_mean",
            "offset_error_ms_mean",
            "beat_f1",
        ):
            assert metrics[key] is not None
        assert metrics["note_f1"] >= 0.85
        assert case["invariants"]["raw_notes_unchanged_by_cleanup_evidence"] is True
        assert case["invariants"]["surviving_notes_exact_raw_subset_all_modes"] is True
        assert case["invariants"]["raw_equals_off"] is True
        assert case["invariants"]["raw_midi_unchanged_by_cleanup_evidence"] is True
        assert case["invariants"]["beat_grid_single_run_reused_for_all_modes"] is True
        assert (
            case["invariants"]["raw_midi_sha256_before"]
            == case["invariants"]["raw_midi_sha256"]
        )
    for mode in ("light", "medium"):
        totals = group["summary"]["cleanup_safety_totals"][mode]
        assert totals["removed_true_matched_total"] == 0
        assert totals["cases_with_true_note_removed"] == []
        assert totals["soft_reference_removed_true_total"] == 0
        assert totals["ornament_reference_removed_true_total"] == 0
        assert totals["chord_notes_removed_true_total"] == 0
        assert totals["all_surviving_notes_keep_exact_raw_timing_and_voice"] is True
        assert totals["beat_f1_unchanged_in_all_cases"] is True
        assert totals["recall_delta_min"] == 0.0
    # Specialised safety checks actually exercised detected soft notes/ornaments/chords.
    soft_safety = by_name["soft_notes"]["safety"]["modes"]["light"]
    assert soft_safety["soft_reference_detected_raw"] == 6
    ornament_safety = by_name["fast_ornaments"]["safety"]["modes"]["light"]
    assert ornament_safety["ornament_reference_detected_raw"] >= 10
    chord_safety = by_name["block_chords"]["safety"]["modes"]["light"]
    assert chord_safety["chord_groups_fully_detected_raw"] == chord_safety["chord_groups_reference_ge3"]
    assert chord_safety["chord_groups_fully_retained_after_cleanup"] == chord_safety["chord_groups_fully_detected_raw"]
    # Suspect flags are non-destructive: some are marked but none force-deleted.
    assert group["summary"]["cleanup_safety_totals"]["light"]["suspect_marked_total"] >= 1
    assert group["summary"]["cleanup_safety_totals"]["light"]["removed_count_total"] == 0
    # Metrics for the three modes must stay identical when no note is filtered.
    assert group["summary"]["mode_metrics"]["light"] == group["summary"]["mode_metrics"]["off"]
    assert group["summary"]["mode_metrics"]["medium"] == group["summary"]["mode_metrics"]["off"]
    assert (tmp_path / "piano_syn" / "piano_results.json").is_file()
    markdown = (tmp_path / "piano_syn" / "piano_report.md").read_text(encoding="utf-8")
    assert "合成钢琴测试集" in markdown and "不混合" in markdown
    assert all((tmp_path / "piano_syn" / "annotations" / f"{name}.mid").is_file() for name in PIANO_REQUIRED_CATEGORIES)


@pytest.mark.real_audio
@pytest.mark.model
def test_real_piano_regression_gate_and_cleanup_safety(tmp_path):
    report = run_piano_regression(
        tmp_path / "piano_real",
        suite="real",
        base_config=TranscriptionConfig(),
    )
    assert report["synthetic"] is None
    group = report["real"]
    assert group["data_kind"] == "real_piano_recordings"
    assert group["fixture_count"] == 3
    assert all(case["real_audio"] is True for case in group["fixtures"])
    assert all(case["synthetic_ground_truth"] is False for case in group["fixtures"])
    assert group["license"] == "CC BY-NC-SA 4.0"
    summary_off = group["summary"]["mode_metrics"]["off"]
    assert summary_off["note_precision"]["mean"] >= 0.88
    assert summary_off["note_recall"]["mean"] >= 0.35
    assert summary_off["note_f1"]["mean"] >= 0.50
    assert summary_off["beat_f1"]["mean"] >= 0.55
    for case in group["fixtures"]:
        metrics = case["metrics_by_mode"]["off"]
        for key in (
            "note_precision",
            "note_recall",
            "note_f1",
            "onset_error_ms_mean",
            "offset_error_ms_mean",
            "beat_f1",
        ):
            assert metrics[key] is not None
        assert case["reference"]["descriptors"]["pedal_event_count"] > 0
        assert case["invariants"]["raw_notes_unchanged_by_cleanup_evidence"] is True
        assert case["invariants"]["surviving_notes_exact_raw_subset_all_modes"] is True
        assert case["invariants"]["raw_equals_off"] is True
        assert case["invariants"]["raw_midi_unchanged_by_cleanup_evidence"] is True
        assert case["invariants"]["beat_grid_single_run_reused_for_all_modes"] is True
    light = group["summary"]["cleanup_safety_totals"]["light"]
    medium = group["summary"]["cleanup_safety_totals"]["medium"]
    # Regression gate around the measured baseline (reported as a known limitation):
    # default light currently removes one real matched short note in Schubert;
    # medium additionally removes two short/overtone notes in Liszt+Schubert.
    assert light["removed_true_matched_total"] <= 1
    assert medium["removed_true_matched_total"] <= 3
    assert light["removed_true_matched_total"] >= 0
    assert light["recall_delta_min"] >= -0.005
    assert medium["recall_delta_min"] >= -0.005
    for mode_totals in (light, medium):
        assert mode_totals["soft_reference_removed_true_total"] == 0
        assert mode_totals["ornament_reference_removed_true_total"] == 0
        assert mode_totals["all_surviving_notes_keep_exact_raw_timing_and_voice"] is True
        assert mode_totals["beat_f1_unchanged_in_all_cases"] is True
    for case in group["fixtures"]:
        for mode in ("light", "medium"):
            safety = case["safety"]["modes"][mode]
            assert len(safety["removed_true_details"]) == safety["removed_raw_notes_matched_to_reference"]
            assert safety["raw_voice_count"] == safety["kept_voice_count"]
            assert safety["voices_lost_entirely"] == []
            for detail in safety["removed_true_details"]:
                assert detail["reason"] and detail["codes"]
    assert (tmp_path / "piano_real" / "piano_results.json").is_file()
    markdown = (tmp_path / "piano_real" / "piano_report.md").read_text(encoding="utf-8")
    assert "真实钢琴录音测试" in markdown and "MAESTRO" in markdown and "ASAP" in markdown
    assert "不是独立的 held-out test split" in markdown
    assert "train 1 段、validation 2 段" in markdown
    assert "识别模式=高精度（Basic Pitch ONNX）" in markdown
