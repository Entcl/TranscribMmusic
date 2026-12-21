from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import transcription_engine.ab_compare as ab_compare
from transcription_engine import CleanupMode, RecognitionMode, TranscriptionConfig
from transcription_engine.ab_compare import (
    build_comparison,
    compute_cleanup_variants,
    extract_filtered_clips,
    generate_cleanup_ab,
    pitch_to_name,
    render_midi_to_wav,
    render_variants_to_wav,
    summarize_notes,
    write_variant_midis,
)
from transcription_engine.errors import AudioLoadError
from transcription_engine.midi_io import read_midi_file
from transcription_engine.models import NoteEvent
from transcription_engine.pipeline import run_pipeline
from transcription_engine.synthetic import build_case


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _core(note: NoteEvent) -> tuple:
    return (note.pitch, note.start, note.end, note.velocity, note.voice)


def _fast_config(**overrides) -> TranscriptionConfig:
    base = TranscriptionConfig(
        mode=RecognitionMode.FAST,
        pitch_confidence_threshold=0.2,
        cleanup_mode=CleanupMode.LIGHT,
    ).to_dict()
    base.update(overrides)
    return TranscriptionConfig.from_mapping(base)


def test_summarize_notes_reports_count_voice_range_and_duration_distribution():
    notes = [
        NoteEvent(60, 0.0, 0.1, voice=0),
        NoteEvent(64, 0.0, 0.5, voice=0),
        NoteEvent(67, 0.2, 1.2, voice=1),
    ]
    stats = summarize_notes(notes)
    assert stats["note_count"] == 3
    assert stats["voice_count"] == 2
    assert stats["voices"] == [0, 1]
    assert stats["pitch_range"] == {
        "min": 60,
        "max": 67,
        "min_name": "C4",
        "max_name": "G4",
        "semitones": 7,
    }
    assert stats["duration_s"]["min"] == pytest.approx(0.1)
    assert stats["duration_s"]["median"] == pytest.approx(0.5)
    assert stats["duration_s"]["max"] == pytest.approx(1.0)
    assert stats["duration_s"]["mean"] == pytest.approx(1.6 / 3.0)
    assert stats["duration_s"]["p10"] < stats["duration_s"]["p90"]
    histogram = stats["duration_histogram"]
    assert sum(row["count"] for row in histogram) == 3
    assert next(row for row in histogram if row["lower_s"] == 0.1 and row["upper_s"] == 0.2)["count"] == 1
    assert next(row for row in histogram if row["lower_s"] == 0.2 and row["upper_s"] == 0.3)["count"] == 0
    assert next(row for row in histogram if row["lower_s"] == 0.1 and row["upper_s"] == 0.2)["label"] == "0.1–0.2s"
    assert pitch_to_name(60) == "C4" and pitch_to_name(69) == "A4" and pitch_to_name(21) == "A0"

    empty = summarize_notes([])
    assert empty["note_count"] == 0 and empty["voice_count"] == 0
    assert empty["pitch_range"]["min"] is None
    assert empty["duration_s"]["median"] is None
    assert sum(row["count"] for row in empty["duration_histogram"]) == 0


def _make_fast_result(tmp_path: Path):
    case = build_case("reverb_sustain")
    source = tmp_path / "reverb_sustain.wav"
    case.write_wav(source)
    result = run_pipeline(source, config=_fast_config(), output_dir=tmp_path / "base")
    return source, result


def test_cleanup_ab_variants_render_clips_and_never_touch_original_files(tmp_path):
    source, result = _make_fast_result(tmp_path)
    raw_midi = Path(result.files["raw_midi"])
    cleaned_midi = Path(result.files["cleaned_midi"])
    raw_hash, cleaned_hash = _sha(raw_midi), _sha(cleaned_midi)
    assert result.cleaned_notes is not None
    assert result.cleanup is not None and result.cleanup.applied

    ab_dir = tmp_path / "ab"
    bundle = generate_cleanup_ab(
        result,
        output_dir=ab_dir,
        source_audio_path=source,
        render_audio=True,
        extract_clips=True,
        overwrite=False,
        render_sample_rate=22050,
    )
    report = bundle["report"]
    variants = bundle["variants"]

    # Original raw and cleaned MIDI bytes are untouched.
    assert _sha(raw_midi) == raw_hash
    assert _sha(cleaned_midi) == cleaned_hash
    assert (ab_dir / "raw_off.mid").read_bytes() == raw_midi.read_bytes()
    assert Path(bundle["midi_paths"]["off"]).resolve() != raw_midi.resolve()
    assert Path(bundle["midi_paths"]["light"]).resolve() != cleaned_midi.resolve()

    # Variants use the same raw notes and existing cleanup rules.
    assert variants["off"]["notes"] == result.notes
    assert [_core(n) for n in variants["light"]["notes"]] == [
        _core(n) for n in result.cleaned_notes
    ]
    assert variants["off"]["report"].applied is False
    assert variants["off"]["report"].removed_count == 0
    assert report["raw_equals_off"] is True
    medium = report["modes"]["medium"]
    assert medium["stats"]["note_count"] == len(variants["medium"]["notes"])
    assert medium["removed_count"] >= 1, "fast reverb_sustain baseline should exercise filtering"
    for item in medium["filtered_notes"]:
        for key in ("pitch", "pitch_name", "start", "end", "duration", "voice", "confidence", "codes", "reason", "removed", "evidence", "time_position", "audition_clip"):
            assert key in item
        assert item["removed"] is True and item["reason"]
        assert item["pitch_name"] == pitch_to_name(item["pitch"])
        position = item["time_position"]
        assert position["start_s"] == pytest.approx(item["start"])
        assert 0.0 <= position["start_ratio"] <= 1.0
        clip = item["audition_clip"]
        clip_path = ab_dir / clip["file"]
        assert clip_path.is_file()
        info = sf.info(str(clip_path))
        assert info.samplerate == 22050 and info.channels == 1
        assert clip["clip_start_s"] <= item["start"]
        assert clip["clip_end_s"] >= item["end"]
        assert clip["clip_duration_s"] == pytest.approx(
            clip["clip_end_s"] - clip["clip_start_s"], abs=1e-3
        )
    # Mode stats cover note count / voice count / range / duration distribution.
    for mode in ("off", "light", "medium"):
        stats = report["modes"][mode]["stats"]
        assert stats == summarize_notes(variants[mode]["notes"])
        assert {"note_count", "voice_count", "pitch_range", "duration_s", "duration_histogram"} <= set(stats)
        assert sum(row["count"] for row in stats["duration_histogram"]) == stats["note_count"]

    # Variant MIDI files read back with the expected note counts and timing.
    for mode, midi_path in bundle["midi_paths"].items():
        assert Path(midi_path).is_file()
        readback = read_midi_file(midi_path)
        expected = variants[mode]["notes"]
        assert len(readback.notes) == len(expected)
        assert readback.unresolved_note_ons == 0
        for got, want in zip(
            sorted(readback.notes, key=lambda n: (n.start, n.pitch, n.end)),
            sorted(expected, key=lambda n: (n.start, n.pitch, n.end)),
        ):
            assert got.pitch == want.pitch
            assert got.velocity == want.velocity
            assert got.start == pytest.approx(want.start, abs=0.0015)
            assert got.end == pytest.approx(want.end, abs=0.0015)

    # Three audition WAVs share duration/sample-rate/instrument and differ when notes differ.
    rendered = bundle["rendered"]
    durations = {meta["duration_s"] for meta in rendered.values()}
    assert len(durations) == 1
    assert rendered["off"]["note_count"] == report["modes"]["off"]["stats"]["note_count"]
    assert rendered["medium"]["note_count"] == medium["stats"]["note_count"]
    for mode, meta in rendered.items():
        info = sf.info(meta["path"])
        assert meta["sample_rate"] == 22050 and info.samplerate == 22050
        assert info.frames == pytest.approx(meta["duration_s"] * 22050, abs=2)
        assert meta["instrument"] == "piano"
        assert meta["renderer"].startswith("transcription_engine.synthetic.render_notes")
    assert rendered["medium"]["wav_sha256"] != rendered["off"]["wav_sha256"]
    assert rendered["medium"]["midi_sha256"] != rendered["off"]["midi_sha256"]

    # Rendering is deterministic when repeated with the same shared settings.
    again = render_variants_to_wav(
        bundle["midi_paths"],
        tmp_path / "ab_again" / "rendered",
        duration_s=report["source"]["duration_s"],
        sample_rate=22050,
        instrument="piano",
        overwrite=False,
    )
    for mode in ("off", "light", "medium"):
        assert again[mode]["wav_sha256"] == rendered[mode]["wav_sha256"]

    # JSON report is persisted and agrees with the in-memory bundle.
    saved = json.loads(Path(bundle["report_path"]).read_text(encoding="utf-8"))
    assert saved["report_type"] == "cleanup_ab_comparison"
    assert saved["modes"]["medium"]["stats"] == medium["stats"]
    assert saved["modes"]["medium"]["filtered_notes"][0]["audition_clip"] == medium["filtered_notes"][0]["audition_clip"]

    # Existing derived files are protected unless overwrite is explicit.
    with pytest.raises(FileExistsError):
        generate_cleanup_ab(result, output_dir=ab_dir, source_audio_path=source)
    with pytest.raises(FileExistsError):
        render_midi_to_wav(bundle["midi_paths"]["off"], rendered["off"]["path"])
    # Originals remain byte-identical after all rendering attempts.
    assert _sha(raw_midi) == raw_hash and _sha(cleaned_midi) == cleaned_hash


def test_recomputed_variants_match_separate_pipeline_runs(tmp_path):
    case = build_case("reverb_sustain")
    source = tmp_path / "source.wav"
    case.write_wav(source)
    light_result = run_pipeline(source, config=_fast_config(), output_dir=tmp_path / "light")
    medium_result = run_pipeline(
        source,
        config=_fast_config(cleanup_mode="medium"),
        output_dir=tmp_path / "medium",
    )
    variants = compute_cleanup_variants(light_result)
    assert light_result.cleanup_evidence is not None
    # The captured evidence is excluded from result.json serialization.
    persisted = json.loads(Path(light_result.files["result_json"]).read_text(encoding="utf-8"))
    assert "cleanup_evidence" not in persisted
    assert [
        note.to_dict() for note in variants["light"]["notes"]
    ] == [note.to_dict() for note in light_result.cleaned_notes]
    assert [
        note.to_dict() for note in variants["medium"]["notes"]
    ] == [note.to_dict() for note in medium_result.cleaned_notes]
    # Raw MIDI, raw notes and beat grid stay identical across cleanup modes.
    assert Path(light_result.files["raw_midi"]).read_bytes() == Path(
        medium_result.files["raw_midi"]
    ).read_bytes()
    assert [note.to_dict() for note in light_result.notes] == [
        note.to_dict() for note in medium_result.notes
    ]
    assert light_result.beat_grid.to_dict() == medium_result.beat_grid.to_dict()
    assert variants["off"]["notes"] == medium_result.notes
    # Variant notes are always an exact subset of the raw notes.
    raw_cores = {_core(note) for note in variants["off"]["notes"]}
    for mode in ("light", "medium"):
        assert {_core(note) for note in variants[mode]["notes"]} <= raw_cores


def test_extract_filtered_clips_segments_the_source_audio_locally(tmp_path):
    sr = 22050
    time = np.arange(sr * 2, dtype=np.float64) / sr
    samples = (0.5 * np.sin(2 * np.pi * 440.0 * time)).astype(np.float32)
    source = tmp_path / "tone.wav"
    sf.write(str(source), samples, sr, subtype="PCM_16")
    loaded = sf.read(str(source), dtype="float32")[0]
    filtered = {
        "light": [
            {"pitch": 69, "start": 0.8, "end": 0.9, "reason": "test", "codes": ["suspect_test"]},
            {"pitch": 60, "start": 0.02, "end": 0.05, "reason": "edge", "codes": ["suspect_edge"]},
        ]
    }
    out = tmp_path / "clips"
    result = extract_filtered_clips(
        source, filtered, out, pre_s=0.1, post_s=0.15, sample_rate=sr, fade_ms=5.0
    )
    assert result["off"] == [] and result["medium"] == []
    first, second = result["light"]
    first_clip = out / Path(first["audition_clip"]["file"]).name
    assert first_clip.is_file()
    assert first["audition_clip"]["clip_start_s"] == pytest.approx(0.7, abs=1e-4)
    assert first["audition_clip"]["clip_end_s"] == pytest.approx(1.05, abs=1e-4)
    audio, clip_sr = sf.read(str(first_clip), dtype="float32")
    assert clip_sr == sr
    first_index = int(round(0.7 * sr))
    assert len(audio) == pytest.approx(0.35 * sr, abs=2)
    fade = int(round(0.005 * sr))
    # Interior exactly follows the local source window; edges have short fades.
    assert np.allclose(
        audio[fade + 10 : -fade - 10],
        loaded[first_index + fade + 10 : first_index + len(audio) - fade - 10],
        atol=2e-3,
    )
    assert abs(float(audio[0])) < 0.02
    # Window near the start of the audio is clamped instead of wrapping.
    assert second["audition_clip"]["clip_start_s"] == 0.0
    assert second["audition_clip"]["clip_end_s"] == pytest.approx(0.2, abs=1e-4)
    # Existing clip files are protected by default.
    with pytest.raises(FileExistsError):
        extract_filtered_clips(source, filtered, out, pre_s=0.1, post_s=0.15)


def test_write_variant_midis_requires_original_raw_and_protects_targets(tmp_path):
    class _Dummy:
        files = {}
        beat_grid = None

    with pytest.raises(FileNotFoundError):
        write_variant_midis(_Dummy(), {}, tmp_path / "out")  # type: ignore[arg-type]
    # A target that would collide with a protected original path is refused.
    raw = tmp_path / "raw_off.mid"
    raw.write_bytes(b"original-do-not-touch")

    class _Protected:
        files = {"raw_midi": str(raw)}
        beat_grid = None

    with pytest.raises(ValueError, match="protected original MIDI"):
        write_variant_midis(_Protected(), {}, tmp_path, overwrite=True)  # type: ignore[arg-type]
    assert raw.read_bytes() == b"original-do-not-touch"


def test_generate_cleanup_ab_refuses_report_only_overwrite(tmp_path):
    source, result = _make_fast_result(tmp_path)
    out = tmp_path / "report_only"
    out.mkdir()
    report = out / "ab_report.json"
    report.write_text("SENTINEL: do not replace", encoding="utf-8")
    with pytest.raises(FileExistsError, match="ab_report.json"):
        generate_cleanup_ab(
            result,
            output_dir=out,
            source_audio_path=source,
            render_audio=False,
            extract_clips=False,
            overwrite=False,
        )
    assert report.read_text(encoding="utf-8") == "SENTINEL: do not replace"
    assert not (out / "raw_off.mid").exists()


def test_write_variant_midis_refuses_a_hard_link_to_the_original(tmp_path):
    original = tmp_path / "original.mid"
    original.write_bytes(b"original-midi-must-survive")
    out = tmp_path / "out"
    out.mkdir()
    os.link(original, out / "raw_off.mid")

    class _HardLinked:
        files = {"raw_midi": str(original)}
        beat_grid = None

    with pytest.raises(ValueError, match="hard-linked original MIDI"):
        write_variant_midis(_HardLinked(), {}, out, overwrite=True)  # type: ignore[arg-type]
    assert original.read_bytes() == b"original-midi-must-survive"


def test_build_comparison_safety_flags_are_measured_and_gate_generation(
    tmp_path, monkeypatch
):
    source, result = _make_fast_result(tmp_path)
    variants = compute_cleanup_variants(result)
    good = build_comparison(result, variants)
    assert good["raw_equals_off"] is True
    assert all(good["safety"].values())

    broken_off = {
        mode: {
            "notes": list(variants[mode]["notes"]),
            "report": variants[mode]["report"],
            "beat_grid": variants[mode].get("beat_grid"),
        }
        for mode in ("off", "light", "medium")
    }
    broken_off["off"]["notes"] = []
    report = build_comparison(result, broken_off)
    assert report["raw_equals_off"] is False
    assert report["safety"]["raw_equals_off"] is False
    assert report["safety"]["surviving_notes_are_exact_raw_subset"] is False

    duplicated = {
        mode: {
            "notes": list(variants[mode]["notes"]),
            "report": variants[mode]["report"],
            "beat_grid": variants[mode].get("beat_grid"),
        }
        for mode in ("off", "light", "medium")
    }
    duplicated["light"]["notes"] = [
        *variants["off"]["notes"],
        variants["off"]["notes"][0],  # same core fields twice: multiset check must fail
    ]
    duplicate_report = build_comparison(result, duplicated)
    assert duplicate_report["safety"]["surviving_notes_are_exact_raw_subset"] is False

    monkeypatch.setattr(
        ab_compare, "compute_cleanup_variants", lambda _result: broken_off
    )
    out = tmp_path / "failed_safety"
    with pytest.raises(ValueError, match="safety validation failed"):
        generate_cleanup_ab(result, output_dir=out, source_audio_path=source)
    assert not (out / "raw_off.mid").exists()
    assert not (out / "ab_report.json").exists()


def test_generate_cleanup_ab_validates_clip_source_before_writing(tmp_path):
    source, result = _make_fast_result(tmp_path)
    out = tmp_path / "source_retry"
    with pytest.raises(AudioLoadError, match="音频文件不存在"):
        generate_cleanup_ab(
            result,
            output_dir=out,
            source_audio_path=tmp_path / "missing.wav",
            render_audio=False,
            extract_clips=True,
        )
    assert not (out / "raw_off.mid").exists()
    assert not (out / "rendered").exists()
    assert not (out / "ab_report.json").exists()

    # The same no-overwrite directory can be retried once the source is valid.
    bundle = generate_cleanup_ab(
        result,
        output_dir=out,
        source_audio_path=source,
        render_audio=False,
        extract_clips=True,
    )
    assert Path(bundle["report_path"]).is_file()
    assert (out / "raw_off.mid").read_bytes() == Path(
        result.files["raw_midi"]
    ).read_bytes()
