from __future__ import annotations

import mido
import numpy as np
import pytest

from transcription_engine.midi_export import export_midi
from transcription_engine.midi_validation import read_midi_notes, validate_midi
from transcription_engine.models import BeatGrid, NoteEvent


def _constant_grid(bpm=120.0, duration=6.0):
    times = np.arange(0.0, duration + 1e-9, 60.0 / bpm)
    return BeatGrid(bpm, times, beats_per_bar=4, steady=True, source="test")


def test_export_creates_independent_voice_tracks_and_roundtrips(tmp_path):
    notes = [
        NoteEvent(60, 0.0, 0.4, 84, 0, 0.9),
        NoteEvent(64, 0.0, 0.5, 76, 1, 0.8),
        NoteEvent(67, 0.0, 0.45, 72, 2, 0.7),
        NoteEvent(62, 0.5, 0.9, 90, 0, 0.91),
        NoteEvent(65, 0.5, 1.0, 82, 1, 0.86),
    ]
    path = tmp_path / "score.mid"
    exported = export_midi(path, notes, _constant_grid(), quantized=False)
    assert exported.note_count == len(notes)
    assert exported.voice_count == 3
    assert exported.track_count == 4
    assert exported.channel_by_voice == {0: 0, 1: 1, 2: 2}
    midi = mido.MidiFile(path)
    assert midi.type == 1
    assert len(midi.tracks) == 4
    names = []
    for track in midi.tracks:
        names.extend(
            message.name for message in track if message.type == "track_name"
        )
    assert "Tempo Map" in names
    assert "Voice 1" in names and "Voice 2" in names and "Voice 3" in names
    report = validate_midi(
        path,
        notes,
        expected_channel_by_voice=exported.channel_by_voice,
    )
    assert report.valid, report.errors
    assert report.note_count == len(notes)
    assert report.track_count == 4
    assert report.stats["tempo_events"] >= 1
    _, parsed, _ = read_midi_notes(path)
    assert sorted(item["pitch"] for item in parsed) == sorted(note.pitch for note in notes)
    assert sorted(item["velocity"] for item in parsed) == sorted(note.velocity for note in notes)


def test_same_pitch_in_different_voices_is_exported_on_different_channels(tmp_path):
    notes = [
        NoteEvent(60, 0.1, 0.8, 80, 0, 0.8),
        NoteEvent(60, 0.1, 0.8, 80, 1, 0.8),
    ]
    path = tmp_path / "same-pitch.mid"
    exported = export_midi(path, notes, _constant_grid())
    _, parsed, _ = read_midi_notes(path)
    assert len(parsed) == 2
    assert {item["channel"] for item in parsed} == {0, 1}
    assert validate_midi(
        path, notes, expected_channel_by_voice=exported.channel_by_voice
    ).valid


def test_variable_tempo_map_roundtrips_without_time_drift(tmp_path):
    beat_times = np.array([0.0, 0.55, 1.15, 1.70, 2.35, 3.05, 3.75, 4.55])
    grid = BeatGrid(
        105.0,
        beat_times,
        steady=False,
        source="test-variable",
        tempo_map=[(float(t), 60.0 / max(float(d), 1e-6)) for t, d in zip(beat_times[:-1], np.diff(beat_times))],
    )
    notes = [
        NoteEvent(60, 0.10, 0.45, 82, 0, 0.8),
        NoteEvent(64, 0.70, 1.25, 75, 1, 0.8),
        NoteEvent(67, 1.30, 1.95, 88, 0, 0.9),
        NoteEvent(72, 2.05, 2.85, 79, 0, 0.7),
        NoteEvent(48, 3.10, 4.22, 92, 1, 0.85),
        NoteEvent(60, 4.55, 5.15, 80, 0, 0.8),
    ]
    path = tmp_path / "variable.mid"
    exported = export_midi(path, notes, grid)
    assert len(exported.tempo_events) >= 3
    assert exported.tempo_events[0]["bpm"] == pytest.approx(60 / 0.55, abs=0.05)
    report = validate_midi(
        path,
        notes,
        expected_channel_by_voice=exported.channel_by_voice,
        time_tolerance_s=0.012,
    )
    assert report.valid, report.errors
    _, parsed, _ = read_midi_notes(path)
    assert max(item["end"] for item in parsed) == pytest.approx(5.15, abs=0.015)
    # The last beat's tempo continues after the final anchor.
    assert all(item["start"] >= 0 for item in parsed)


def test_empty_score_exports_valid_empty_midi(tmp_path):
    path = tmp_path / "empty.mid"
    exported = export_midi(path, [], _constant_grid())
    assert exported.note_count == 0
    report = validate_midi(path, [])
    assert report.valid, report.errors
    assert report.note_count == 0
    assert report.warnings


def test_validation_rejects_unmatched_note_off(tmp_path):
    midi = mido.MidiFile(type=1, ticks_per_beat=480)
    track = mido.MidiTrack()
    track.append(mido.Message("note_off", note=60, velocity=0, channel=0, time=0))
    track.append(mido.MetaMessage("end_of_track", time=0))
    midi.tracks.append(track)
    path = tmp_path / "broken.mid"
    midi.save(path)
    report = validate_midi(path)
    assert report.valid is False
    assert any("note_off" in error for error in report.errors)


def test_validation_detects_expected_note_mismatch(tmp_path):
    notes = [NoteEvent(60, 0.0, 0.3)]
    path = tmp_path / "match.mid"
    exported = export_midi(path, notes, _constant_grid())
    mismatch = validate_midi(
        path,
        [NoteEvent(61, 0.0, 0.3)],
        expected_channel_by_voice=exported.channel_by_voice,
    )
    assert mismatch.valid is False
    assert mismatch.errors


def test_time_signature_exported_when_meter_is_confident(tmp_path):
    path = tmp_path / "meter.mid"
    grid = BeatGrid(120.0, np.arange(0, 4.1, 0.5), beats_per_bar=4, steady=True, source="test")
    export_midi(path, [NoteEvent(60, 0.0, 0.4)], grid)
    midi = mido.MidiFile(path)
    signatures = [
        message
        for track in midi.tracks
        for message in track
        if message.type == "time_signature"
    ]
    assert len(signatures) == 1
    assert signatures[0].numerator == 4
