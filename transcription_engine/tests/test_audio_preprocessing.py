from __future__ import annotations

import math

import numpy as np
import pytest
import soundfile as sf

from transcription_engine.audio_loader import AudioData, load_audio
from transcription_engine.errors import AudioLoadError, PreprocessingError
from transcription_engine.preprocessing import preprocess_audio, resample_audio


def test_load_wav_resamples_and_downmixes(tmp_path):
    sr = 44100
    time = np.arange(sr) / sr
    left = 0.4 * np.sin(2 * np.pi * 440 * time)
    right = 0.2 * np.sin(2 * np.pi * 440 * time)
    stereo = np.column_stack([left, right]).astype(np.float32)
    path = tmp_path / "stereo.wav"
    sf.write(path, stereo, sr)
    loaded = load_audio(path, target_sample_rate=22050)
    assert loaded.sample_rate == 22050
    assert loaded.channels == 1
    assert loaded.samples.ndim == 1
    assert loaded.original_channels == 2
    assert loaded.duration_s == pytest.approx(1.0, abs=0.01)
    expected = resample_audio(stereo.mean(axis=1), sr, 22050)
    assert np.corrcoef(loaded.samples[:4000], expected[:4000])[0, 1] > 0.95


def test_load_no_mono_keeps_channels(tmp_path):
    sr = 22050
    data = np.zeros((sr // 2, 2), dtype=np.float32)
    data[:, 0] = 0.1
    data[:, 1] = -0.1
    path = tmp_path / "two.wav"
    sf.write(path, data, sr)
    loaded = load_audio(path, target_sample_rate=22050, mono=False)
    assert loaded.samples.ndim == 2
    assert loaded.channels == 2


def test_load_truncates_to_max_seconds(tmp_path):
    sr = 22050
    path = tmp_path / "long.wav"
    sf.write(path, np.full(sr * 3, 0.1, dtype=np.float32), sr)
    loaded = load_audio(path, target_sample_rate=sr, max_seconds=0.5)
    assert len(loaded.samples) == sr // 2
    assert loaded.metadata["truncated_to_seconds"] == 0.5


def test_missing_and_bad_audio_raise_explicit_error(tmp_path):
    with pytest.raises(AudioLoadError):
        load_audio(tmp_path / "missing.wav")
    bad = tmp_path / "bad.wav"
    bad.write_text("not audio")
    with pytest.raises(AudioLoadError):
        load_audio(bad)


def test_preprocess_removes_dc_filters_and_normalises():
    sr = 22050
    time = np.arange(sr) / sr
    signal = (0.2 + 0.3 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
    audio = AudioData("x", signal, sr, sr, 1, "test")
    processed = preprocess_audio(audio, target_sample_rate=sr)
    assert processed.sample_rate == sr
    assert processed.duration_s == pytest.approx(1.0, abs=1e-6)
    assert processed.peak_after == pytest.approx(0.95, rel=1e-4)
    assert abs(float(np.mean(processed.samples))) < 0.01
    # 15 Hz component is below the 30 Hz high-pass and should be strongly attenuated.
    slow = AudioData(
        "slow",
        (0.4 * np.sin(2 * np.pi * 15 * time)).astype(np.float32),
        sr,
        sr,
        1,
        "test",
    )
    filtered = preprocess_audio(slow, target_sample_rate=sr)
    reference = preprocess_audio(
        AudioData(
            "high",
            (0.4 * np.sin(2 * np.pi * 440 * time)).astype(np.float32),
            sr,
            sr,
            1,
            "test",
        ),
        target_sample_rate=sr,
    )
    # A 30 Hz Butterworth high-pass cannot eliminate 15 Hz completely, but it
    # must cut its energy relative to the same-amplitude pass-band reference.
    assert float(np.sqrt(np.mean(filtered.samples**2))) < 0.5 * float(
        np.sqrt(np.mean(reference.samples**2))
    )


def test_preprocess_rejects_silence_and_preserves_resampling_axis():
    sr = 22050
    silence = AudioData("silence", np.zeros(sr, dtype=np.float32), sr, sr, 1, "test")
    with pytest.raises(PreprocessingError):
        preprocess_audio(silence)
    samples = np.sin(np.arange(1000) * 0.1).astype(np.float32)
    output = resample_audio(samples, 44100, 22050)
    assert len(output) == pytest.approx(500, abs=2)
