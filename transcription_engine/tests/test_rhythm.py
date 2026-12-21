from __future__ import annotations

import numpy as np
import pytest

from transcription_engine.audio_loader import AudioData
from transcription_engine.beat_tracking import track_beats
from transcription_engine.errors import BeatTrackingError, OnsetDetectionError
from transcription_engine.evaluation import _event_match_f1
from transcription_engine.models import OnsetAnalysis
from transcription_engine.onset_detection import (
    combine_onset_envelopes,
    detect_onsets,
)
from transcription_engine.preprocessing import preprocess_audio
from transcription_engine.synthetic import build_case


def _case_onsets(case):
    audio = AudioData(
        case.name,
        case.audio,
        case.sample_rate,
        case.sample_rate,
        1,
        "synthetic",
    )
    pre = preprocess_audio(audio)
    return pre, detect_onsets(pre.samples, pre.sample_rate)


def _clicks(times, duration_s=3.0, sr=22050):
    rng = np.random.default_rng(7)
    signal = np.zeros(int(duration_s * sr), dtype=np.float32)
    for onset in times:
        start = int(onset * sr)
        length = min(int(0.025 * sr), len(signal) - start)
        burst = rng.standard_normal(length) * np.exp(-np.arange(length) / (0.004 * sr)) * 0.3
        signal[start : start + length] += burst.astype(np.float32)
    return signal, sr


def test_detect_onsets_localises_clicks():
    expected = [0.5, 1.0, 1.5, 2.0]
    signal, sr = _clicks(expected)
    analysis = detect_onsets(signal, sr)
    assert len(analysis.onset_times) >= 3
    for target in expected:
        assert float(np.min(np.abs(analysis.onset_times - target))) < 0.035
    assert float(np.max(analysis.strengths)) > 0.5
    assert len(analysis.times) == len(analysis.envelope)
    assert analysis.summary()["method"] == "magnitude_spectral_flux"


def test_silence_has_no_onsets_and_short_signal_raises():
    analysis = detect_onsets(np.zeros(22050, dtype=np.float32), 22050)
    assert len(analysis.onset_times) == 0
    assert float(np.max(analysis.envelope)) == 0.0
    with pytest.raises(OnsetDetectionError):
        detect_onsets(np.zeros(100, dtype=np.float32), 22050)


def test_combined_envelope_with_zero_pitch_weight_is_audio_envelope():
    signal, sr = _clicks([0.4, 0.9])
    analysis = detect_onsets(signal, sr)
    from transcription_engine.models import PitchAnalysis

    pitch = PitchAnalysis(
        "dummy",
        analysis.times,
        np.zeros((len(analysis.times), 88), dtype=np.float32),
        np.ones((len(analysis.times), 88), dtype=np.float32),
    )
    times, combined = combine_onset_envelopes(analysis, pitch, pitch_weight=0.0)
    np.testing.assert_allclose(times, analysis.times)
    np.testing.assert_allclose(combined, analysis.envelope, atol=1e-7)


@pytest.mark.parametrize(
    "case_name",
    ["single_melody", "syncopation", "triplets", "fast_notes", "piano_chords"],
)
def test_beat_tracker_matches_synthetic_reference(case_name):
    case = build_case(case_name)
    pre, onset_analysis = _case_onsets(case)
    grid = track_beats(
        onset_analysis,
        pre.duration_s,
        samples=pre.samples,
        sample_rate=pre.sample_rate,
    )
    matched = _event_match_f1(case.beat_times, grid.beat_times, 0.07)
    assert matched["f1"] >= 0.93
    true_bpm = 60.0 / float(np.median(np.diff(case.beat_times)))
    assert grid.bpm == pytest.approx(true_bpm, rel=0.04)
    assert grid.steady is True
    assert grid.tempo_map


def test_tempo_ramp_is_not_forced_to_constant_bpm():
    case = build_case("tempo_ramp")
    pre, onset_analysis = _case_onsets(case)
    grid = track_beats(
        onset_analysis,
        pre.duration_s,
        samples=pre.samples,
        sample_rate=pre.sample_rate,
    )
    matched = _event_match_f1(case.beat_times, grid.beat_times, 0.07)
    assert grid.steady is False
    assert len(grid.tempo_map) > 4
    assert matched["f1"] >= 0.90
    assert grid.tempo_map[-1][1] > grid.tempo_map[0][1] * 1.15


def test_manual_bpm_grid_aligns_to_onsets_and_preserves_phase():
    sr = 22050
    step = 256 / sr
    times = np.arange(0, 4.0, step)
    envelope = np.zeros(len(times), dtype=np.float32)
    expected = 0.2 + np.arange(0, 8) * 0.5
    for value in expected:
        index = int(round(value / step))
        envelope[max(0, index - 1) : index + 2] = 1.0
    analysis = OnsetAnalysis(
        times, envelope, expected.astype(float), np.ones(len(expected), dtype=np.float32), step
    )
    grid = track_beats(analysis, 4.0, manual_bpm=120.0)
    matched = _event_match_f1(expected, grid.beat_times, 0.07)
    assert matched["f1"] >= 0.95
    assert grid.bpm == 120.0
    assert grid.steady is True
    assert grid.tempo_map == [(0.0, 120.0)]


def test_silent_auto_beat_tracking_raises():
    sr = 22050
    times = np.arange(0, 2.0, 256 / sr)
    analysis = OnsetAnalysis(
        times,
        np.zeros(len(times), dtype=np.float32),
        np.array([], dtype=float),
        np.array([], dtype=np.float32),
        256 / sr,
    )
    with pytest.raises(BeatTrackingError):
        track_beats(analysis, 2.0)
