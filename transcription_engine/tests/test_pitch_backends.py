from __future__ import annotations

import numpy as np
import pytest

from transcription_engine import RecognitionMode, TranscriptionConfig
from transcription_engine.errors import PitchDetectionError
from transcription_engine.model_manager import ModelManager
from transcription_engine.pitch_detection import (
    BasicPitchONNXBackend,
    DspHarmonicBackend,
    _aligned_window_frames,
    create_pitch_backend,
)
from transcription_engine.synthetic import build_case


@pytest.mark.model
def test_basic_pitch_backend_has_true_polyphonic_activations_and_correct_grid(project_root):
    case = build_case("piano_chords")
    model_path = project_root / "models" / "basic_pitch_icassp2022_onnx" / "nmp.onnx"
    if not model_path.is_file():
        pytest.skip("Basic Pitch ONNX model is not present in the cache")
    backend = BasicPitchONNXBackend(model_path, device="cpu", batch_size=2)
    analysis = backend.infer(case.audio, case.sample_rate)
    assert isinstance(backend, BasicPitchONNXBackend)
    assert analysis.note_activations.shape == (len(analysis.times), 88)
    assert analysis.onset_activations.shape == analysis.note_activations.shape
    assert analysis.fundamental_energy is not None
    assert analysis.fundamental_energy.shape == analysis.note_activations.shape
    assert analysis.metadata["providers"]["used"] == ["CPUExecutionProvider"]
    assert len(analysis.times) == int(np.ceil(len(case.audio) / 256))
    assert analysis.times[1] - analysis.times[0] == pytest.approx(256 / 22050)
    assert analysis.times[-1] < case.duration_s + 0.02
    active = analysis.note_activations[(analysis.times >= 0.25) & (analysis.times <= 0.5)].mean(axis=0)
    top_pitches = set(int(index + 21) for index in np.argsort(active)[-4:])
    assert {60, 64, 67}.issubset(top_pitches)
    assert analysis.metadata["windows"] >= 1


@pytest.mark.model
def test_high_precision_backend_creation_uses_verified_cache(project_root):
    config = TranscriptionConfig(model_dir=str(project_root / "models"))
    backend = create_pitch_backend(config)
    assert isinstance(backend, BasicPitchONNXBackend)
    assert backend.provider_selection.used


@pytest.mark.model
def test_cuda_request_either_uses_cuda_or_explicitly_falls_back_to_cpu(project_root):
    model_path = project_root / "models" / "basic_pitch_icassp2022_onnx" / "nmp.onnx"
    if not model_path.is_file():
        pytest.skip("Basic Pitch ONNX model is not present in the cache")
    backend = BasicPitchONNXBackend(model_path, device="cuda")
    selection = backend.provider_selection
    if "CUDAExecutionProvider" in selection.available:
        assert "CUDAExecutionProvider" in selection.used
    else:
        assert selection.fallback is True
        assert selection.used == ["CPUExecutionProvider"]
        assert "CUDA" in selection.warning


def test_missing_model_with_download_disabled_is_explicit(tmp_path):
    config = TranscriptionConfig(
        mode=RecognitionMode.HIGH_ACCURACY,
        model_dir=str(tmp_path / "empty-models"),
        ensure_model=False,
    )
    with pytest.raises(PitchDetectionError):
        create_pitch_backend(config, ModelManager(tmp_path / "empty-models"))


def test_dsp_backend_is_multi_pitch_and_model_free():
    case = build_case("piano_chords")
    backend = DspHarmonicBackend(hop_length=256, iterations=32)
    analysis = backend.infer(case.audio, case.sample_rate)
    assert analysis.backend == "dsp_harmonic_cqt_nmf"
    assert analysis.note_activations.shape == (len(analysis.times), 88)
    assert analysis.note_activations.max() <= 1.0
    active = analysis.note_activations[
        (analysis.times >= 0.28) & (analysis.times <= 0.5)
    ].mean(axis=0)
    top = set(int(index + 21) for index in np.argsort(active)[-4:])
    assert {60, 64, 67}.issubset(top)


def test_fast_backend_does_not_need_model(tmp_path):
    backend = create_pitch_backend(
        TranscriptionConfig(mode=RecognitionMode.FAST, model_dir=str(tmp_path / "absent"))
    )
    assert isinstance(backend, DspHarmonicBackend)


def test_window_alignment_uses_fractional_positions_and_covers_without_gaps():
    n_frames = 800
    starts = list(range(0, 800 * 256, 36164))
    covered = np.zeros(n_frames, dtype=np.int32)
    for start in starts:
        indices, lower, upper, fraction = _aligned_window_frames(start, n_frames)
        if len(indices):
            covered[indices] += 1
            assert np.all((fraction >= 0) & (fraction < 1))
            assert np.all((lower >= 0) & (lower <= upper) & (upper < 142))
    assert covered.min() >= 1
    target, lower, upper, fraction = _aligned_window_frames(36164, n_frames)
    positions = target.astype(float) - 36164 / 256
    valid = (positions >= 0) & (positions <= 141)
    values = lower.astype(float) * (1 - fraction) + upper.astype(float) * fraction
    np.testing.assert_allclose(values[valid], positions[valid], atol=1e-6)
    # The old whole-window rounding would make the first retained frame at n=142
    # equal exactly 0 instead of the fractional 0.734375.
    assert fraction[target == 142][0] == pytest.approx(0.734375, abs=1e-6)
