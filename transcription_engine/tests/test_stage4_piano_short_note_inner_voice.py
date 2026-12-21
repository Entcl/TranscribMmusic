from __future__ import annotations

import json

import numpy as np
import pytest

from transcription_engine import CleanupMode, TranscriptionConfig
from transcription_engine.event_fusion import fuse_note_events
from transcription_engine.models import NoteEvent
from transcription_engine.note_cleanup import cleanup_notes
from transcription_engine.note_detection import decode_note_events
from transcription_engine.polyphonic_analysis import filter_overtone_notes


def _zero_energy(times: np.ndarray) -> np.ndarray:
    return np.zeros((len(times), 88), dtype=np.float32)


def test_fast_same_pitch_reattack_after_short_rescue_is_not_merged():
    config = TranscriptionConfig(min_note_duration_s=0.05, onset_snap_tolerance_s=0)
    times = np.arange(60, dtype=np.float64) * 0.01
    frames = np.zeros((len(times), 88), dtype=np.float32)
    onsets = np.zeros_like(frames)
    column = 60 - 21
    frames[10:16, column] = 0.42
    onsets[10, column] = 0.90
    frames[20:40, column] = 0.85
    onsets[20, column] = 0.92
    decoded = decode_note_events(
        frames,
        onsets,
        times,
        frame_threshold=0.5,
        onset_threshold=0.5,
        min_note_duration_s=0.05,
        allow_frame_only_notes=False,
    )
    fused = fuse_note_events(
        decoded,
        None,
        config,
        audio_duration_s=0.6,
        fundamental_energy=_zero_energy(times),
        energy_times=times,
    )
    repeated = [note for note in fused.notes if note.pitch == 60]

    assert len(repeated) == 2
    assert [note.start for note in repeated] == pytest.approx([0.10, 0.20])
    assert "short_local_evidence" in repeated[0].flags
    assert all("continuation_merged" not in note.flags for note in repeated)
    assert fused.diagnostics["same_pitch_duplicates_removed"] == 0


def test_chord_inner_voice_short_local_candidate_is_kept_with_outer_voices():
    config = TranscriptionConfig(min_note_duration_s=0.05, onset_snap_tolerance_s=0)
    times = np.arange(60, dtype=np.float64) * 0.01
    frames = np.zeros((len(times), 88), dtype=np.float32)
    onsets = np.zeros_like(frames)
    for pitch in (48, 67):
        column = pitch - 21
        frames[10:40, column] = 0.85
        onsets[10, column] = 0.92
    inner_column = 64 - 21
    frames[10:16, inner_column] = 0.42
    onsets[10, inner_column] = 0.90
    decoded = decode_note_events(
        frames,
        onsets,
        times,
        frame_threshold=0.5,
        onset_threshold=0.5,
        min_note_duration_s=0.05,
        allow_frame_only_notes=False,
    )
    fused = fuse_note_events(
        decoded,
        None,
        config,
        audio_duration_s=0.6,
        fundamental_energy=_zero_energy(times),
        energy_times=times,
    )
    inner = [note for note in fused.notes if note.pitch == 64]

    assert len(inner) == 1
    assert inner[0].start == pytest.approx(0.10)
    assert "short_local_evidence" in inner[0].flags
    assert {note.pitch for note in fused.notes} == {48, 64, 67}


def test_short_local_evidence_rescues_high_confidence_short_frames():
    frames = np.zeros((60, 88), dtype=np.float32)
    onsets = np.zeros_like(frames)
    times = np.arange(len(frames), dtype=np.float64) * 0.01
    column = 60 - 21
    frames[10:16, column] = 0.42  # above 0.75 * threshold, below threshold
    onsets[10, column] = 0.90

    events = decode_note_events(
        frames,
        onsets,
        times,
        frame_threshold=0.5,
        onset_threshold=0.5,
        min_note_duration_s=0.05,
        allow_frame_only_notes=False,
    )

    assert len(events) == 1
    assert events[0].pitch == 60
    assert events[0].start == pytest.approx(0.10)
    assert events[0].end == pytest.approx(0.16)
    assert events[0].confidence >= 0.60
    assert "short_local_evidence" in events[0].flags

    # The same sub-threshold activation with weaker onset evidence is not
    # admitted: the global frame threshold has not been lowered.
    weak = onsets.copy()
    weak[10, column] = 0.60
    assert (
        decode_note_events(
            frames,
            weak,
            times,
            frame_threshold=0.5,
            onset_threshold=0.5,
            min_note_duration_s=0.05,
            allow_frame_only_notes=False,
        )
        == []
    )

    # A long sub-threshold region is outside the short-note rescue scope.
    long_frames = frames.copy()
    long_frames[10:30, column] = 0.42
    assert (
        decode_note_events(
            long_frames,
            onsets,
            times,
            frame_threshold=0.5,
            onset_threshold=0.5,
            min_note_duration_s=0.05,
            allow_frame_only_notes=False,
        )
        == []
    )


def test_short_local_evidence_cannot_trigger_overtone_removal_but_ghost_is_filtered():
    times = np.arange(0.0, 2.0, 0.01, dtype=np.float64)
    energy = np.zeros((len(times), 88), dtype=np.float32)
    mask = (times >= 0.2) & (times < 1.0)
    energy[mask, 65 - 21] = 1.0
    energy[mask, 77 - 21] = 0.428
    lower = NoteEvent(
        65,
        0.2,
        1.0,
        confidence=0.51,
        onset_strength=0.63,
        flags=("short_local_evidence",),
    )
    upper = NoteEvent(
        77, 0.2, 1.0, confidence=0.72, onset_strength=0.86
    )
    filtered, suspicions = filter_overtone_notes([lower, upper], energy, times)

    assert upper in filtered
    assert not any(
        item.candidate_pitch == 77 and item.removed for item in suspicions
    )

    # A normal lower note still gives the unchanged overtone rule its effect.
    control, _ = filter_overtone_notes(
        [lower.copy_with(flags=()), upper], energy, times
    )
    assert upper not in control

    # Actual harmonic ghosts are still filtered.
    ghost_energy = np.zeros_like(energy)
    ghost_energy[mask, 48 - 21] = 1.0
    ghost_energy[mask, 60 - 21] = 0.1
    ghost = NoteEvent(60, 0.2, 1.0)
    ghost_filtered, _ = filter_overtone_notes(
        [NoteEvent(48, 0.2, 1.0), ghost], ghost_energy, times
    )
    assert ghost not in ghost_filtered


def test_cleanup_modes_keep_the_short_local_optimized_notes():
    times = np.arange(0.0, 2.0, 0.01, dtype=np.float64)
    energy = np.zeros((len(times), 88), dtype=np.float32)
    onset_act = np.zeros_like(energy)
    notes = [
        NoteEvent(60, 0.20, 0.52, confidence=0.85, onset_strength=0.90),
        NoteEvent(
            64,
            0.20,
            0.26,
            confidence=0.65,
            onset_strength=0.86,
            flags=("short_local_evidence",),
        ),
        NoteEvent(67, 0.20, 0.52, confidence=0.80, onset_strength=0.86),
    ]
    for note in notes:
        column = note.pitch - 21
        mask = (times >= note.start) & (times < note.end)
        energy[mask, column] = 0.8
        peak = int(round(note.start / 0.01))
        onset_act[peak, column] = note.onset_strength

    kept_shapes: list[tuple[tuple[int, float, float], ...]] = []
    for mode in (CleanupMode.OFF, CleanupMode.LIGHT, CleanupMode.MEDIUM):
        result = cleanup_notes(
            notes,
            config=TranscriptionConfig(cleanup_mode=mode),
            fundamental_energy=energy,
            energy_times=times,
            pitch_onset_activations=onset_act,
            pitch_times=times,
        )
        assert result.report.before_count == 3
        assert result.report.removed_count == 0
        assert [note.pitch for note in result.notes] == [60, 64, 67]
        kept_shapes.append(
            tuple((note.pitch, note.start, note.end) for note in result.notes)
        )

    expected = tuple((note.pitch, note.start, note.end) for note in notes)
    assert kept_shapes == [expected, expected, expected]


def test_committed_task2_report_matches_official_comparison(project_root):
    data = json.loads(
        (
            project_root
            / "docs"
            / "benchmarks"
            / "piano_stage4_task2_optimization.json"
        ).read_text(encoding="utf-8")
    )
    report = (
        project_root
        / "docs"
        / "benchmarks"
        / "piano_stage4_task2_optimization_report.md"
    ).read_text(encoding="utf-8")

    assert data["report_type"] == "stage4_piano_task2_optimization"
    assert data["baseline_commit"] == "2f2e696"
    assert data["methodology"]["modes"] == ["off", "light", "medium"]
    assert data["baseline_snapshot"]["config"]["pitch_confidence_threshold"] == 0.5
    assert data["optimized_snapshot"]["config"]["pitch_confidence_threshold"] == 0.5
    assert data["summary"]["off"]["baseline"]["note_recall"] == 0.4058
    assert data["summary"]["off"]["optimized"]["note_recall"] == 0.42822
    assert data["summary"]["off"]["optimized"]["note_precision"] == 0.92111
    assert data["summary"]["off"]["optimized"]["note_f1"] == 0.57488
    for mode in ("off", "light", "medium"):
        assert data["cases"]["lost_matches"]["count_by_mode"][mode] == 0
        assert data["cases"]["newly_matched"]["count_by_mode"][mode] == 65
        assert data["cases"]["new_false_positives"]["count_by_mode"][mode] == 8
        assert data["extras"][mode]["new_count"] == 8
        assert data["extras"][mode]["new_pitch_region"] == {"mid": 8}
        assert data["extras"][mode]["new_duration_bucket"] == {
            ">80-150 ms": 4,
            ">40-80 ms": 4,
        }
        assert data["ablation"]["reattack_only"]["decision"].startswith("rejected")
        assert data["ablation"]["short_local_only"]["decision"] == "adopted final"
    assert data["strata"]["off"]["short_note"]["optimized"]["recall"] == 0.38947
    assert data["strata"]["off"]["chord_inner_voice"]["optimized"]["recall"] == 0.28059
    assert (
        data["strata"]["off"]["simultaneous_dense_polyphony"]["optimized"]["recall"]
        == 0.30337
    )
    assert data["validation"]["synthetic_regression_gates_passed"] is True
    assert "## 0. 修改文件清单" in report
    assert "## 2. 三模式完整对比" in report
    assert "同音重击'强证据保护'实验已主动撤回" in report
    assert "**164 passed**" not in report
