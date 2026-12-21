from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from transcription_engine import (
    CleanupMode,
    QuantizationMode,
    RecognitionMode,
    RhythmGrid,
    TranscriptionConfig,
)
from transcription_engine.errors import StageExecutionError
from transcription_engine.evaluation import evaluate_transcription
from transcription_engine.pipeline import TranscriptionEngine, run_pipeline
from transcription_engine.synthetic import build_case


def _write_wave(tmp_path: Path, case_name: str) -> tuple[Path, object]:
    case = build_case(case_name)
    path = tmp_path / f"{case_name}.wav"
    case.write_wav(path)
    return path, case


@pytest.mark.model
def test_high_accuracy_pipeline_end_to_end_polyphonic(tmp_path):
    audio_path, case = _write_wave(tmp_path, "bass_with_chords")
    events = []
    result = run_pipeline(
        audio_path,
        config=TranscriptionConfig(),
        output_dir=tmp_path / "out",
        progress=events.append,
    )
    metrics = evaluate_transcription(
        case.reference_notes(),
        result.notes,
        reference_beats=case.beat_times.tolist(),
        estimated_beats=result.beat_grid.beat_times.tolist(),
    )
    assert metrics["note_f1"] >= 0.90
    assert metrics["note_recall"] >= 0.90
    assert metrics["beat_f1"] >= 0.90
    assert result.pitch_backend == "basic_pitch_onnx"
    assert len({note.voice for note in result.notes}) >= 2
    assert result.quantization is None
    assert result.quantized_notes is None
    assert "quantized_midi" not in result.files
    for key in ("raw_midi", "notes_raw_json", "notes_raw_csv", "diagnostics_json", "result_json"):
        assert Path(result.files[key]).is_file()
    assert all(validation.valid for validation in result.validation)
    assert result.validation[0].stats["expected_note_match_count"] == len(result.notes)
    assert Path(result.files["raw_midi"]).stat().st_size > 0

    fractions = [event.fraction for event in events]
    assert fractions == sorted(fractions)
    assert fractions[0] == 0.0
    assert fractions[-1] == 1.0
    stage_ids = {event.stage for event in events}
    assert {
        "audio_load",
        "preprocess",
        "pitch",
        "note_decode",
        "onset",
        "beat",
        "fusion",
        "voice",
        "quantization",
        "export",
        "midi_validation",
    } <= stage_ids


@pytest.mark.model
def test_optional_quantization_creates_separate_verified_midi(tmp_path):
    audio_path, case = _write_wave(tmp_path, "piano_chords")
    config = TranscriptionConfig(
        quantization=QuantizationMode.MEDIUM,
        rhythm_grid=RhythmGrid.EIGHTH,
    )
    result = run_pipeline(audio_path, config=config, output_dir=tmp_path / "quantized")
    assert result.quantization is not None
    assert result.quantization.applied is True
    assert result.quantized_notes is not None
    assert Path(result.files["raw_midi"]).is_file()
    assert Path(result.files["quantized_midi"]).is_file()
    assert Path(result.files["notes_quantized_json"]).is_file()
    assert result.raw_midi != result.quantized_midi
    assert len(result.notes) == len(result.quantized_notes)
    assert all("quantized" in note.flags for note in result.quantized_notes)
    # The raw notes stay untouched in memory and JSON.
    raw_payload = __import__("json").loads(
        Path(result.files["notes_raw_json"]).read_text(encoding="utf-8")
    )
    for raw, original in zip(raw_payload, result.notes):
        assert raw["start"] == round(original.start, 6)
        assert raw["end"] == round(original.end, 6)
    quant_payload = __import__("json").loads(
        Path(result.files["notes_quantized_json"]).read_text(encoding="utf-8")
    )
    assert all("raw_start" in item and "quantized" in " ".join(item.get("flags", [])) for item in quant_payload)
    assert all(validation.valid for validation in result.validation)
    # raw + default cleaned copy + quantized copy
    assert len(result.validation) == 3
    assert Path(result.files["cleaned_midi"]).is_file()
    # Reusing the directory with quantization off must not leave stale files
    # from the previous quantized run.
    old_quantized = Path(result.files["quantized_midi"])
    old_quantized_notes = Path(result.files["notes_quantized_json"])
    second = run_pipeline(
        audio_path,
        config=TranscriptionConfig(),
        output_dir=tmp_path / "quantized",
    )
    assert "quantized_midi" not in second.files
    assert "notes_quantized_json" not in second.files
    assert not old_quantized.exists()
    assert not old_quantized_notes.exists()
    assert Path(second.files["raw_midi"]).is_file()
    assert Path(second.files["cleaned_midi"]).is_file()


@pytest.mark.model
def test_cleanup_exports_separate_cleaned_midi_without_touching_raw_or_timing(tmp_path):
    audio_path, case = _write_wave(tmp_path, "polyphonic_counterpoint")
    raw_dir = tmp_path / "off"
    cleaned_dir = tmp_path / "medium"
    raw_result = run_pipeline(
        audio_path,
        config=TranscriptionConfig(cleanup_mode=CleanupMode.OFF),
        output_dir=raw_dir,
    )
    medium_config = TranscriptionConfig(cleanup_mode=CleanupMode.MEDIUM)
    medium_config = TranscriptionConfig.from_mapping(
        {**medium_config.to_dict(), **case.config_overrides}
    )
    result = run_pipeline(audio_path, config=medium_config, output_dir=cleaned_dir)

    cleanup = result.cleanup
    assert cleanup is not None and cleanup.applied is True
    assert cleanup.mode == "medium"
    assert cleanup.before_count == len(result.notes) == raw_result.cleanup.before_count
    assert cleanup.after_count == len(result.cleaned_notes) < cleanup.before_count
    assert cleanup.removed_count == cleanup.before_count - cleanup.after_count
    assert len(cleanup.filtered_notes) == cleanup.removed_count
    for item in cleanup.filtered_notes:
        for key in ("pitch", "start", "end", "confidence", "reason", "codes"):
            assert key in item
        assert item["reason"]
    # Raw MIDI/JSON and beat grid are untouched and identical with cleanup off.
    assert Path(result.files["raw_midi"]).is_file()
    assert Path(result.files["cleaned_midi"]).is_file()
    assert result.raw_midi != result.cleaned_midi
    assert raw_result.notes == result.notes
    assert result.beat_grid.to_dict() == raw_result.beat_grid.to_dict()
    for key in ("notes_raw_json", "notes_cleaned_json", "notes_cleaned_csv", "cleanup_report_json"):
        assert Path(result.files[key]).is_file()
    raw_payload = __import__("json").loads(
        Path(result.files["notes_raw_json"]).read_text(encoding="utf-8")
    )
    cleaned_payload = __import__("json").loads(
        Path(result.files["notes_cleaned_json"]).read_text(encoding="utf-8")
    )
    assert len(raw_payload) == cleanup.before_count
    assert len(cleaned_payload) == cleanup.after_count
    report_payload = __import__("json").loads(
        Path(result.files["cleanup_report_json"]).read_text(encoding="utf-8")
    )
    assert report_payload["before_count"] == cleanup.before_count
    assert report_payload["after_count"] == cleanup.after_count
    assert len(report_payload["filtered_notes"]) == cleanup.removed_count
    # Every cleaned note keeps the exact original timing/pitch/voice.
    raw_keys = {
        (item["pitch"], item["start"], item["end"], item["voice"]) for item in raw_payload
    }
    for item in cleaned_payload:
        assert (item["pitch"], item["start"], item["end"], item["voice"]) in raw_keys
    # Validation covers raw, cleaned and valid note counts.
    assert all(validation.valid for validation in result.validation)
    assert len(result.validation) == 2
    validation_names = {Path(item.path).name for item in result.validation}
    assert validation_names == {"raw.mid", "cleaned.mid"}

    # Switching cleanup off in the same directory removes stale cleaned files.
    off_again = run_pipeline(
        audio_path,
        config=TranscriptionConfig.from_mapping(
            {**TranscriptionConfig(cleanup_mode=CleanupMode.OFF).to_dict(), **case.config_overrides}
        ),
        output_dir=cleaned_dir,
    )
    assert "cleaned_midi" not in off_again.files
    assert "notes_cleaned_json" not in off_again.files
    assert not (cleaned_dir / "cleaned.mid").exists()
    assert not (cleaned_dir / "notes_cleaned.json").exists()
    assert not (cleaned_dir / "cleanup_report.json").exists()
    assert Path(off_again.files["raw_midi"]).is_file()


def test_fast_dsp_pipeline_and_hpss_option_work_without_model(tmp_path):
    audio_path, case = _write_wave(tmp_path, "single_melody")
    config = TranscriptionConfig(
        mode=RecognitionMode.FAST,
        pitch_confidence_threshold=0.20,
        source_separation=True,
        quantization=QuantizationMode.LIGHT,
        rhythm_grid=RhythmGrid.EIGHTH,
    )
    result = run_pipeline(audio_path, config=config, output_dir=tmp_path / "fast")
    assert result.pitch_backend == "dsp_harmonic_cqt_nmf"
    assert result.diagnostics["separation"]["used"] is True
    assert "不是乐器" in result.diagnostics["separation"]["warning"]
    assert result.beat_grid is not None
    assert result.notes
    assert result.quantization is not None and result.quantization.applied
    assert Path(result.files["quantized_midi"]).is_file()
    assert all(validation.valid for validation in result.validation)
    metrics = evaluate_transcription(case.reference_notes(), result.notes)
    assert metrics["note_f1"] >= 0.80


def test_silent_audio_fails_in_preprocess_stage(tmp_path):
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros(22050, dtype=np.float32), 22050)
    with pytest.raises(StageExecutionError) as info:
        run_pipeline(
            path,
            config=TranscriptionConfig(mode=RecognitionMode.FAST),
            output_dir=tmp_path / "silent",
        )
    assert info.value.stage == "preprocess"
    assert "静音" in str(info.value)


def test_engine_requires_explicit_config_type():
    with pytest.raises(TypeError):
        TranscriptionEngine("not-a-config")  # type: ignore[arg-type]


def _run_cli(project_root: Path, *args: str, timeout: int = 180):
    return subprocess.run(
        [sys.executable, "-m", "transcription_engine", *args],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def test_cli_help_models_and_fast_transcribe(project_root, tmp_path):
    helped = _run_cli(project_root, "--help")
    assert helped.returncode == 0
    assert "transcribe" in helped.stdout and "benchmark" in helped.stdout
    assert "ab" in helped.stdout and "piano-benchmark" in helped.stdout
    listed = _run_cli(project_root, "models", "list", "--model-dir", str(tmp_path / "models"))
    assert listed.returncode == 0
    assert "basic_pitch_icassp2022_onnx" in listed.stdout
    assert "Apache-2.0" in listed.stdout
    audio_path, _case = _write_wave(tmp_path, "pickup_melody")
    out = tmp_path / "cli_out"
    result = _run_cli(
        project_root,
        "transcribe",
        str(audio_path),
        "--mode",
        "fast",
        "--threshold",
        "0.2",
        "--output-dir",
        str(out),
        "--quiet",
    )
    assert result.returncode == 0, result.stderr
    assert (out / "raw.mid").is_file()
    assert (out / "result.json").is_file()
    assert (out / "cleaned.mid").is_file()
    assert (out / "cleanup_report.json").is_file()
    assert "完成" in result.stdout
    assert "误识别清理" in result.stdout

    # Cleanup is optional and can be disabled explicitly.
    out_off = tmp_path / "cli_out_off"
    result_off = _run_cli(
        project_root,
        "transcribe",
        str(audio_path),
        "--mode",
        "fast",
        "--threshold",
        "0.2",
        "--cleanup",
        "off",
        "--output-dir",
        str(out_off),
        "--quiet",
    )
    assert result_off.returncode == 0, result_off.stderr
    assert (out_off / "raw.mid").is_file()
    assert not (out_off / "cleaned.mid").exists()
    assert not (out_off / "cleanup_report.json").exists()


def test_cli_ab_writes_three_variants_and_rendered_auditions_without_touching_raw(
    project_root, tmp_path
):
    import hashlib
    import json

    audio_path, _case = _write_wave(tmp_path, "pickup_melody")
    out = tmp_path / "ab_cli"
    completed = _run_cli(
        project_root,
        "ab",
        str(audio_path),
        "--mode",
        "fast",
        "--threshold",
        "0.2",
        "--output-dir",
        str(out),
        "--quiet",
    )
    assert completed.returncode == 0, completed.stderr
    assert "清理 A/B 对照" in completed.stdout
    base_raw = out / "base" / "raw.mid"
    ab_dir = out / "ab"
    assert base_raw.is_file()
    for name in ("raw_off.mid", "cleaned_light.mid", "cleaned_medium.mid", "ab_report.json"):
        assert (ab_dir / name).is_file(), name
    for mode in ("off", "light", "medium"):
        assert (ab_dir / "rendered" / f"rendered_{mode}.wav").is_file()
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest(base_raw) == digest(ab_dir / "raw_off.mid")
    report = json.loads((ab_dir / "ab_report.json").read_text(encoding="utf-8"))
    assert report["report_type"] == "cleanup_ab_comparison"
    assert set(report["modes"]) == {"off", "light", "medium"}
    assert report["raw_equals_off"] is True
    assert all(report["safety"].values())
    for mode in ("off", "light", "medium"):
        stats = report["modes"][mode]["stats"]
        assert {"note_count", "voice_count", "pitch_range", "duration_s", "duration_histogram"} <= set(stats)

    report_digest = digest(ab_dir / "ab_report.json")
    refused = _run_cli(
        project_root,
        "ab",
        str(audio_path),
        "--mode",
        "fast",
        "--threshold",
        "0.2",
        "--output-dir",
        str(out),
        "--quiet",
    )
    assert refused.returncode != 0
    assert "FileExistsError" in refused.stderr
    assert digest(ab_dir / "ab_report.json") == report_digest
    assert digest(base_raw) == digest(ab_dir / "raw_off.mid")

    allowed = _run_cli(
        project_root,
        "ab",
        str(audio_path),
        "--mode",
        "fast",
        "--threshold",
        "0.2",
        "--output-dir",
        str(out),
        "--overwrite",
        "--quiet",
    )
    assert allowed.returncode == 0, allowed.stderr
    assert json.loads((ab_dir / "ab_report.json").read_text(encoding="utf-8"))[
        "raw_equals_off"
    ] is True
