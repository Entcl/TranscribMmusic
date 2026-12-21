from __future__ import annotations

import numpy as np
import pytest

from transcription_engine import TranscriptionConfig
from transcription_engine.event_fusion import (
    fuse_note_events,
    merge_transcription_sources,
    restrict_to_monophonic,
    snap_onsets,
)
from transcription_engine.models import NoteEvent, OnsetAnalysis
from transcription_engine.voice_assignment import (
    assign_voices,
    compute_max_polyphony,
    compute_note_timbres,
)


def _onsets(times, strengths=None, envelope_n=300, step=0.01):
    grid = np.arange(envelope_n) * step
    strengths = strengths or [0.9] * len(times)
    return OnsetAnalysis(
        grid,
        np.zeros(envelope_n, dtype=np.float32),
        np.asarray(times, dtype=float),
        np.asarray(strengths, dtype=np.float32),
        step,
    )


def test_snap_onsets_shifts_start_and_preserves_duration():
    notes = [NoteEvent(60, 0.53, 1.03, onset_strength=0.2)]
    snapped, count, shifts = snap_onsets(notes, _onsets([0.50]), tolerance_s=0.035)
    assert count == 1
    assert snapped[0].start == pytest.approx(0.5)
    assert snapped[0].duration == pytest.approx(notes[0].duration)
    assert snapped[0].onset_strength == pytest.approx(0.9)
    assert shifts == [pytest.approx(-0.03)]
    too_far, count2, _ = snap_onsets(notes, _onsets([0.40]), tolerance_s=0.035)
    assert count2 == 0
    assert too_far[0].start == notes[0].start


def test_fusion_removes_short_and_duplicate_notes_without_touching_input():
    config = TranscriptionConfig(min_note_duration_s=0.08, onset_snap_tolerance_s=0)
    candidates = [
        NoteEvent(60, 0.10, 0.50, confidence=0.7),
        NoteEvent(60, 0.11, 0.55, confidence=0.9),
        NoteEvent(64, 0.2, 0.25, confidence=0.9),
        NoteEvent(67, 0.2, 0.8, confidence=0.8),
    ]
    before = [(note.start, note.end) for note in candidates]
    fused = fuse_note_events(
        candidates, None, config, audio_duration_s=1.0
    )
    assert [(note.start, note.end) for note in candidates] == before
    assert fused.diagnostics["short_notes_removed"] == 1
    assert fused.diagnostics["same_pitch_duplicates_removed"] == 1
    assert sorted(note.pitch for note in fused.notes) == [60, 67]
    assert next(note for note in fused.notes if note.pitch == 60).confidence == 0.9


def test_frame_only_continuation_merges_and_real_reattack_is_kept():
    config = TranscriptionConfig(min_note_duration_s=0.05, onset_snap_tolerance_s=0)
    candidates = [
        NoteEvent(60, 0.1, 0.5, confidence=0.8, onset_strength=0.9),
        NoteEvent(
            60, 0.51, 0.7, confidence=0.4, onset_strength=0.2, flags=("frame_only",)
        ),
        NoteEvent(64, 0.1, 0.5, confidence=0.8, onset_strength=0.9),
        NoteEvent(64, 0.55, 0.75, confidence=0.8, onset_strength=0.92),
    ]
    fused = fuse_note_events(candidates, None, config, audio_duration_s=1.0)
    p60 = [note for note in fused.notes if note.pitch == 60]
    p64 = [note for note in fused.notes if note.pitch == 64]
    assert len(p60) == 1
    assert p60[0].end == pytest.approx(0.7)
    assert "continuation_merged" in p60[0].flags
    assert len(p64) == 2
    assert fused.diagnostics["same_pitch_duplicates_removed"] == 1


def test_energy_without_rise_merges_continuation_but_rise_keeps_attack():
    config = TranscriptionConfig(min_note_duration_s=0.05, onset_snap_tolerance_s=0)
    times = np.arange(100) * 0.01
    energy = np.zeros((100, 88), dtype=np.float32)
    candidates = [
        NoteEvent(60, 0.1, 0.5, confidence=0.8, onset_strength=0.9),
        NoteEvent(60, 0.51, 0.75, confidence=0.8, onset_strength=0.9),
        NoteEvent(64, 0.1, 0.5, confidence=0.8, onset_strength=0.9),
        NoteEvent(64, 0.51, 0.75, confidence=0.8, onset_strength=0.9),
    ]
    # p60 has no energy rise at the second onset -> one continuing note.
    energy[:, 60 - 21] = 0.5
    # p64 jumps at 0.51 -> keep two independently attacked notes.
    energy[:, 64 - 21] = 0.05
    energy[51:, 64 - 21] = 0.8
    fused = fuse_note_events(
        candidates,
        None,
        config,
        audio_duration_s=1.0,
        fundamental_energy=energy,
        energy_times=times,
    )
    assert len([note for note in fused.notes if note.pitch == 60]) == 1
    assert len([note for note in fused.notes if note.pitch == 64]) == 2


def test_monophonic_mode_returns_one_voice_and_no_overlap():
    notes = [
        NoteEvent(60, 0.0, 1.0, confidence=0.9),
        NoteEvent(64, 0.0, 1.0, confidence=0.8),
        NoteEvent(67, 0.0, 1.0, confidence=0.85),
        NoteEvent(64, 0.5, 0.9, confidence=0.8),
    ]
    result = restrict_to_monophonic(notes)
    assert len(result) == 1
    assert {note.voice for note in result} == {0}
    assert "monophonic_selection" in result[0].flags
    for left, right in zip(result, result[1:]):
        assert left.end <= right.start + 1e-9


def test_monophonic_configuration_fuses_to_one_voice():
    config = TranscriptionConfig(polyphonic=False, onset_snap_tolerance_s=0)
    fused = fuse_note_events(
        [
            NoteEvent(60, 0.1, 0.9, confidence=0.7),
            NoteEvent(67, 0.1, 0.9, confidence=0.9),
            NoteEvent(64, 0.5, 1.1, confidence=0.8),
        ],
        None,
        config,
        audio_duration_s=1.5,
    )
    assert len(fused.notes) == 1
    assert fused.notes[0].pitch == 67
    assert fused.diagnostics["monophonic_removed"] == 2


def test_conservative_source_merge_adds_only_nonduplicate_high_confidence_notes():
    primary = [NoteEvent(60, 0.5, 1.0, confidence=0.9)]
    secondary = [
        NoteEvent(60, 0.52, 1.0, confidence=0.95),
        NoteEvent(64, 0.55, 0.9, confidence=0.8),
        NoteEvent(67, 0.7, 1.0, confidence=0.4),
    ]
    merged, stats = merge_transcription_sources(primary, secondary)
    assert sorted(note.pitch for note in merged) == [60, 64]
    assert stats == {"secondary_added": 1, "secondary_skipped": 2}
    assert "secondary_source" in next(note for note in merged if note.pitch == 64).flags


def test_voice_assignment_gives_chord_notes_distinct_voices():
    notes = [
        NoteEvent(60, 0.0, 1.0),
        NoteEvent(64, 0.0, 1.0),
        NoteEvent(67, 0.0, 1.0),
    ]
    assigned, diagnostics = assign_voices(notes)
    assert [note.voice for note in sorted(assigned, key=lambda n: -n.pitch)] == [0, 1, 2]
    assert diagnostics["voice_count"] == 3
    assert diagnostics["max_polyphony"] == 3


def test_voice_assignment_uses_continuity_not_only_pitch_sorting():
    notes = [
        NoteEvent(72, 0.0, 0.9),
        NoteEvent(48, 0.0, 0.9),
        NoteEvent(71, 0.95, 2.0),
        NoteEvent(50, 0.95, 2.0),
        NoteEvent(69, 2.05, 3.0),
        NoteEvent(52, 2.05, 3.0),
    ]
    assigned, diagnostics = assign_voices(notes)
    voices = {(note.pitch, note.voice) for note in assigned}
    high = {voice for pitch, voice in voices if pitch in {72, 71, 69}}
    low = {voice for pitch, voice in voices if pitch in {48, 50, 52}}
    assert len(high) == 1 and len(low) == 1
    assert high != low
    assert diagnostics["voice_count"] == 2
    assert diagnostics["overlap_violations"] == 0


def test_manual_voice_count_keeps_notes_and_reports_overlap():
    notes = [
        NoteEvent(60, 0.0, 1.0),
        NoteEvent(64, 0.0, 1.0),
        NoteEvent(67, 0.0, 1.0),
    ]
    assigned, diagnostics = assign_voices(notes, voice_count=1)
    assert len(assigned) == 3
    assert {note.voice for note in assigned} == {0}
    assert diagnostics["overlap_violations"] >= 2


def test_polyphony_and_timbre_features():
    notes = [
        NoteEvent(60, 0.0, 1.0),
        NoteEvent(64, 0.5, 1.5),
        NoteEvent(67, 1.0, 2.0),
    ]
    assert compute_max_polyphony(notes) == 2
    sr = 22050
    time = np.arange(sr) / sr
    sine = np.sin(2 * np.pi * 440 * time).astype(np.float32)
    noise = np.random.default_rng(0).standard_normal(sr).astype(np.float32) * 0.1
    sine_timbre = compute_note_timbres(sine, sr, [NoteEvent(60, 0.2, 0.7)])
    noise_timbre = compute_note_timbres(noise, sr, [NoteEvent(60, 0.2, 0.7)])
    assert len(sine_timbre) == 1 and len(noise_timbre) == 1
    assert float(noise_timbre[0]) > float(sine_timbre[0])


def test_timbre_feature_can_separate_same_register_streams():
    notes = [
        NoteEvent(60, 0.0, 0.4),
        NoteEvent(72, 0.5, 0.9),
        NoteEvent(60, 1.0, 1.4),
        NoteEvent(72, 1.5, 1.9),
    ]
    timbres = [1000.0, 1000.0, 5000.0, 5000.0]
    assigned, diagnostics = assign_voices(notes, voice_count=2, timbre=timbres)
    assert diagnostics["voice_count"] == 2
    pairs = [(note.start, note.voice) for note in assigned]
    by_time = dict(pairs)
    assert by_time[0.0] == by_time[0.5]  # same timbre stream
    assert by_time[1.0] == by_time[1.5]
    assert by_time[0.0] != by_time[1.0]
