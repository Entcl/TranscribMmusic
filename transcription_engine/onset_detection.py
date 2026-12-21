"""Audio-only onset detection using linear-magnitude spectral flux."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from .errors import OnsetDetectionError
from .models import OnsetAnalysis, PitchAnalysis


def spectral_flux_envelope(
    samples: np.ndarray,
    sample_rate: int,
    *,
    hop_length: int = 256,
    n_fft: int = 2048,
    log_scale: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return STFT frame times, raw linear-magnitude flux and log spectrum.

    Linear magnitude (rather than heavily log-compressed magnitude) keeps the
    flux maximum close to the attack.  Log-compressing tiny pre-echo effects
    from the centred analysis window can make the onset appear 30-60 ms early.
    The ``log_scale`` argument is retained in the signature for callers that
    inspect the returned log spectrum; it deliberately does not drive the flux.
    """
    import librosa

    signal = np.asarray(samples, dtype=np.float32)
    if signal.ndim != 1 or len(signal) < n_fft:
        raise OnsetDetectionError(f"起音检测需要单声道音频且至少 {n_fft} 个采样")
    stft = librosa.stft(
        signal,
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        window="hann",
        center=True,
    )
    magnitude = np.abs(stft).astype(np.float32)
    log_magnitude = np.log1p(float(log_scale) * magnitude)
    # Frame 0 is compared with silence so abrupt starts at t=0 are represented.
    # Use linear magnitude for timing: a Hann-window pre-echo enters the window
    # early; log compression makes that tiny pre-echo look like a false peak.
    difference = np.diff(magnitude, axis=1, prepend=np.zeros((magnitude.shape[0], 1)))
    positive = np.maximum(difference, 0.0)
    # A gentle high-frequency weighting balances the many low bins in a linear
    # STFT and keeps attacks of bright instruments visible.
    freqs = np.linspace(0.0, sample_rate / 2.0, magnitude.shape[0], dtype=np.float32)
    weights = 1.0 + 0.25 * np.log1p(freqs / 1000.0)
    flux = np.sum(positive * weights[:, None], axis=0)
    flux = flux.astype(np.float32)
    times = librosa.frames_to_time(
        np.arange(len(flux)), sr=int(sample_rate), hop_length=int(hop_length)
    ).astype(np.float64)
    return times, flux, log_magnitude


def detect_onsets(
    samples: np.ndarray,
    sample_rate: int,
    *,
    hop_length: int = 256,
    n_fft: int = 2048,
    delta: float = 0.06,
    wait_frames: int = 3,
    local_window_s: float = 0.45,
    min_peak: float = 0.025,
    rollback_frames: int = 0,
) -> OnsetAnalysis:
    """Detect onset times independently from pitch and beat analysis.

    A local-median adaptive threshold is used so quiet passages are not ignored;
    a global percentile only establishes the envelope's unit scale.
    """
    try:
        times, raw_flux, _ = spectral_flux_envelope(
            samples, sample_rate, hop_length=hop_length, n_fft=n_fft
        )
        if not len(raw_flux) or float(np.max(raw_flux)) <= 1e-12:
            return OnsetAnalysis(
                times=times,
                envelope=np.zeros_like(raw_flux),
                onset_times=np.array([], dtype=float),
                strengths=np.array([], dtype=float),
                frame_duration_s=hop_length / float(sample_rate),
                metadata={"method": "magnitude_spectral_flux", "reason": "no spectral flux"},
            )
        reference = float(np.percentile(raw_flux, 99.0))
        envelope = np.clip(raw_flux / max(reference, 1e-9), 0.0, 1.0).astype(np.float32)
        window = max(5, int(round(local_window_s * sample_rate / hop_length)))
        local_median = median_filter(envelope, size=window, mode="nearest")
        threshold = np.maximum(float(min_peak), local_median + float(delta))
        peaks, properties = find_peaks(
            envelope,
            height=threshold,
            distance=max(1, int(wait_frames)),
            prominence=max(0.012, float(delta) * 0.35),
        )
        onset_times: list[float] = []
        strengths: list[float] = []
        for peak in peaks:
            # Optional rollback exists for very slow/noisy attacks.  The default
            # of zero keeps the actual magnitude-flux maximum, which tracks the
            # attack of a Hann-windowed STFT to roughly one hop.
            start = int(peak)
            for step in range(1, int(rollback_frames) + 1):
                previous = peak - step
                if previous < 0:
                    break
                if envelope[previous] <= envelope[start]:
                    start = previous
                else:
                    break
            # Parabolic sub-frame interpolation for a less quantised timestamp.
            interpolated = float(start)
            if 0 < peak < len(envelope) - 1:
                left, center, right = (
                    float(envelope[peak - 1]),
                    float(envelope[peak]),
                    float(envelope[peak + 1]),
                )
                denominator = left - 2.0 * center + right
                if abs(denominator) > 1e-9:
                    interpolated = float(peak) + float(
                        np.clip(0.5 * (left - right) / denominator, -0.5, 0.5)
                    )
            onset_times.append(float(np.interp(interpolated, np.arange(len(times)), times)))
            strengths.append(float(envelope[peak]))
        return OnsetAnalysis(
            times=times,
            envelope=envelope,
            onset_times=np.asarray(onset_times, dtype=np.float64),
            strengths=np.asarray(strengths, dtype=np.float32),
            frame_duration_s=hop_length / float(sample_rate),
            metadata={
                "method": "magnitude_spectral_flux",
                "raw_flux_reference_p99": reference,
                "delta": float(delta),
                "wait_frames": int(wait_frames),
                "local_window_s": float(local_window_s),
                "min_peak": float(min_peak),
                "rollback_frames": int(rollback_frames),
                "peaks": int(len(peaks)),
            },
        )
    except OnsetDetectionError:
        raise
    except Exception as exc:
        raise OnsetDetectionError(f"起音检测失败: {type(exc).__name__}: {exc}") from exc


def combine_onset_envelopes(
    audio_onsets: OnsetAnalysis,
    pitch_analysis: PitchAnalysis,
    *,
    pitch_weight: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse the audio envelope with max-per-frame pitch onset evidence.

    The returned time axis is the audio STFT grid, so it stays independent of
    the pitch backend's frame rate.
    """
    audio_times = np.asarray(audio_onsets.times, dtype=np.float64)
    audio_env = np.asarray(audio_onsets.envelope, dtype=np.float32)
    if pitch_weight <= 0.0:
        return audio_times.copy(), audio_env.copy()
    if not len(pitch_analysis.times) or not len(audio_times):
        return audio_times, audio_env
    pitch_envelope = np.max(pitch_analysis.onset_activations, axis=1).astype(np.float32)
    if len(pitch_analysis.times) == 1:
        interpolated = np.full_like(audio_env, float(pitch_envelope[0]))
    else:
        interpolated = np.interp(
            audio_times,
            pitch_analysis.times,
            pitch_envelope,
            left=0.0,
            right=0.0,
        ).astype(np.float32)
    mixed = np.maximum(
        0.0,
        (1.0 - float(pitch_weight)) * audio_env + float(pitch_weight) * interpolated,
    )
    peak = float(np.percentile(mixed, 99.0)) if mixed.size else 0.0
    if peak > 1e-9:
        mixed = np.clip(mixed / peak, 0.0, 1.0).astype(np.float32)
    return audio_times, mixed
