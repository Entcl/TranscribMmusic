from __future__ import annotations

import numpy as np
import pytest

from transcription_engine import (
    BeatMode,
    NoteEvent,
    QuantizationMode,
    RecognitionMode,
    RhythmGrid,
    TranscriptionConfig,
)
from transcription_engine.errors import ConfigError
from transcription_engine.models import (
    MIDI_PITCH_COUNT,
    BeatGrid,
    OnsetAnalysis,
    PitchAnalysis,
)


def test_note_event_required_fields_and_roundtrip():
    note = NoteEvent(pitch=60, start=1.25, end=1.8, velocity=85, voice=2, confidence=0.92)
    payload = note.to_dict()
    assert payload["pitch"] == 60
    assert payload["start"] == 1.25
    assert payload["end"] == 1.8
    assert payload["velocity"] == 85
    assert payload["voice"] == 2
    assert payload["confidence"] == pytest.approx(0.92)
    restored = NoteEvent.from_dict(payload)
    assert restored.pitch == note.pitch
    assert restored.start == note.start
    assert restored.end == note.end
    assert restored.voice == note.voice


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pitch": 128, "start": 0.0, "end": 1.0},
        {"pitch": -1, "start": 0.0, "end": 1.0},
        {"pitch": 60, "start": 1.0, "end": 1.0},
        {"pitch": 60, "start": float("nan"), "end": 1.0},
        {"pitch": 60, "start": 0.0, "end": float("inf")},
        {"pitch": 60, "start": 0.0, "end": 1.0, "voice": -1},
    ],
)
def test_note_event_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        NoteEvent(**kwargs)


def test_note_event_clamps_confidence_velocity_and_flags():
    note = NoteEvent(
        pitch=61,
        start=0.0,
        end=0.2,
        velocity=200,
        confidence=1.8,
        flags=["frame_only", "x"],
    )
    assert note.velocity == 127
    assert note.confidence == 1.0
    assert note.flags == ("frame_only", "x")
    assert note.duration == pytest.approx(0.2)
    copy = note.copy_with(voice=4)
    assert copy.voice == 4
    assert note.voice == 0  # raw object not edited


def test_config_defaults_and_mapping_roundtrip():
    config = TranscriptionConfig()
    assert config.mode is RecognitionMode.HIGH_ACCURACY
    assert config.polyphonic is True
    assert config.source_separation is False
    assert config.quantization is QuantizationMode.OFF
    assert config.rhythm_grid is RhythmGrid.AUTO
    assert config.pitch_confidence_threshold == 0.5
    assert config.min_note_duration_s == 0.05
    assert config.voice_count is None
    restored = TranscriptionConfig.from_mapping(config.to_dict())
    assert restored == config


def test_config_rejects_bad_values():
    with pytest.raises(ConfigError):
        TranscriptionConfig(pitch_confidence_threshold=0.0)
    with pytest.raises(ConfigError):
        TranscriptionConfig(min_note_duration_s=0.0)
    with pytest.raises(ConfigError):
        TranscriptionConfig(voice_count=0)
    with pytest.raises(ConfigError):
        TranscriptionConfig(device="tpu")
    with pytest.raises(ConfigError):
        TranscriptionConfig(beat_mode=BeatMode.MANUAL, manual_bpm=None)
    with pytest.raises(ConfigError):
        TranscriptionConfig(beat_mode=BeatMode.MANUAL, manual_bpm=5)
    with pytest.raises(ConfigError):
        TranscriptionConfig.from_mapping({"mode": "magic"})


def test_config_presets():
    assert TranscriptionConfig.preset("fast").mode is RecognitionMode.FAST
    assert TranscriptionConfig.preset("高精度").mode is RecognitionMode.HIGH_ACCURACY
    with pytest.raises(ConfigError):
        TranscriptionConfig.preset("unknown")


def test_pitch_and_onset_analysis_validate_shapes():
    times = np.arange(5) * 0.01
    note = np.zeros((5, MIDI_PITCH_COUNT), dtype=np.float32)
    onset = np.zeros_like(note)
    analysis = PitchAnalysis("test", times, note, onset)
    assert analysis.summary()["frames"] == 5
    with pytest.raises(ValueError):
        PitchAnalysis("test", times, note[:, :87], onset)
    with pytest.raises(ValueError):
        PitchAnalysis("test", times, note, onset, fundamental_energy=note[:4])
    onset_analysis = OnsetAnalysis(times, np.zeros(5), np.array([]), np.array([]), 0.01)
    assert onset_analysis.summary()["onsets"] == 0


def test_beat_grid_validates_strict_time_order():
    grid = BeatGrid(120.0, np.array([0.0, 0.5, 1.0]), source="test")
    assert grid.median_period == pytest.approx(0.5)
    with pytest.raises(ValueError):
        BeatGrid(120.0, np.array([0.0, 0.5, 0.5]))
    with pytest.raises(ValueError):
        BeatGrid(0.0, np.array([0.0, 0.5]))
