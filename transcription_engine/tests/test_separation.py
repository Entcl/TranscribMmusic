from __future__ import annotations

import numpy as np
import pytest

from transcription_engine.errors import PreprocessingError
from transcription_engine.separation import separate_hpss


@pytest.fixture
def mixed_signal():
    sr = 22050
    time = np.arange(sr) / sr
    harmonic = 0.3 * np.sin(2 * np.pi * 440 * time) + 0.15 * np.sin(2 * np.pi * 880 * time)
    rng = np.random.default_rng(4)
    transients = np.zeros_like(time)
    for start in (0.25, 0.75):
        index = int(start * sr)
        transients[index : index + 800] += (
            rng.standard_normal(800) * np.exp(-np.arange(800) / 160.0) * 0.4
        )
    return (harmonic + transients).astype(np.float32), sr


def test_disabled_returns_input_as_harmonic(mixed_signal):
    signal, sr = mixed_signal
    result = separate_hpss(signal, sr, enabled=False)
    assert result.used is False
    assert result.percussive is None
    np.testing.assert_allclose(result.harmonic, signal)
    assert result.summary()["used"] is False


def test_hpss_outputs_preserve_shape_and_energy(mixed_signal):
    signal, sr = mixed_signal
    result = separate_hpss(signal, sr, enabled=True)
    assert result.used is True
    assert result.percussive is not None
    assert result.harmonic.shape == signal.shape
    assert result.percussive.shape == signal.shape
    assert np.isfinite(result.harmonic).all() and np.isfinite(result.percussive).all()
    reconstructed = result.harmonic + result.percussive
    assert np.corrcoef(signal, reconstructed)[0, 1] > 0.99
    assert result.metadata["harm_energy_ratio"] > 0
    assert "不是乐器" in result.warning


def test_hpss_too_short_raises():
    with pytest.raises(PreprocessingError):
        separate_hpss(np.zeros(100, dtype=np.float32), 22050, enabled=True)
