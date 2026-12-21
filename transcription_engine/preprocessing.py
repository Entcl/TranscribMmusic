"""Deterministic audio cleaning before analysis.

Timestamps are preserved: no silence trimming or leading-padding is performed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd
from typing import Any

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .audio_loader import AudioData
from .errors import PreprocessingError

ANALYSIS_SAMPLE_RATE = 22050


@dataclass
class PreprocessedAudio:
    samples: np.ndarray
    sample_rate: int
    source_duration_s: float
    duration_s: float
    peak_before: float
    peak_after: float
    dc_offset: float
    highpass_hz: float | None
    normalized: bool
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


def _as_mono(samples: np.ndarray) -> np.ndarray:
    array = np.asarray(samples, dtype=np.float32)
    if array.ndim == 2:
        array = array.mean(axis=1, dtype=np.float32)
    if array.ndim != 1:
        raise PreprocessingError("音频样本必须是 1-D 或 2-D 数组")
    if len(array) == 0:
        raise PreprocessingError("音频样本为空")
    if not np.isfinite(array).all():
        raise PreprocessingError("音频样本含 NaN 或 Inf")
    return array


def resample_audio(samples: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32)
    if source_sr == target_sr:
        return samples.copy()
    factor = gcd(int(source_sr), int(target_sr))
    up, down = int(target_sr) // factor, int(source_sr) // factor
    return np.asarray(resample_poly(samples, up, down, axis=0), dtype=np.float32)


def preprocess_audio(
    audio: AudioData,
    *,
    target_sample_rate: int = ANALYSIS_SAMPLE_RATE,
    highpass_hz: float = 30.0,
    normalize_peak: float = 0.95,
    max_seconds: float | None = None,
) -> PreprocessedAudio:
    """High-pass, remove DC and peak-normalise while preserving the time axis."""

    try:
        if target_sample_rate <= 0:
            raise PreprocessingError("target_sample_rate 必须为正")
        warnings: list[str] = []
        source_duration = audio.duration_s
        source_samples = audio.samples
        if source_samples.ndim == 2:
            # Downmix exactly like the loader does, keeping the duration.
            source_samples = source_samples.mean(axis=1, dtype=np.float32)
        samples = np.asarray(source_samples, dtype=np.float32)
        if audio.sample_rate != target_sample_rate:
            samples = resample_audio(samples, audio.sample_rate, target_sample_rate)
        if max_seconds is not None:
            if max_seconds <= 0:
                raise PreprocessingError("max_seconds 必须为正")
            limit = int(round(float(max_seconds) * target_sample_rate))
            if len(samples) > limit:
                samples = samples[:limit]
                warnings.append(f"音频被截断到 {max_seconds:g}s")
        samples = _as_mono(samples)
        peak_before = float(np.max(np.abs(samples)))
        if peak_before < 1e-7:
            raise PreprocessingError("音频为静音（峰值小于 1e-7）")
        dc_offset = float(np.mean(samples, dtype=np.float64))
        samples = samples - dc_offset
        if highpass_hz and highpass_hz > 0 and len(samples) > 32:
            nyquist = target_sample_rate / 2.0
            if highpass_hz < nyquist:
                sos = butter(2, highpass_hz / nyquist, btype="highpass", output="sos")
                try:
                    samples = sosfiltfilt(sos, samples).astype(np.float32)
                except ValueError as exc:
                    warnings.append(f"高通滤波未应用（音频过短）: {exc}")
            else:
                warnings.append("highpass_hz 高于 Nyquist，未执行高通滤波")
        peak = float(np.max(np.abs(samples)))
        if peak < 1e-7:
            raise PreprocessingError("音频经预处理后为静音")
        normalized = False
        if normalize_peak is not None and normalize_peak > 0 and peak > 0:
            normalized = True
            samples = samples * np.float32(float(normalize_peak) / peak)
        peak_after = float(np.max(np.abs(samples)))
        return PreprocessedAudio(
            samples=np.asarray(samples, dtype=np.float32),
            sample_rate=int(target_sample_rate),
            source_duration_s=source_duration,
            duration_s=float(len(samples) / target_sample_rate),
            peak_before=peak_before,
            peak_after=peak_after,
            dc_offset=dc_offset,
            highpass_hz=highpass_hz if highpass_hz > 0 else None,
            normalized=normalized,
            warnings=tuple(warnings),
            metadata={"source_sample_rate": audio.sample_rate, "source_format": audio.source_format},
        )
    except PreprocessingError:
        raise
    except Exception as exc:
        raise PreprocessingError(f"预处理失败: {type(exc).__name__}: {exc}") from exc
