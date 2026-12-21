"""Independent tempo/beat tracking with a dynamic-programming beat tracker.

The tempo curve is estimated from local onset autocorrelation, then beats are
placed by a DP that permits tempo change.  No note pitches or fixed metronome
grid are used.  Manual BPM builds a phase-aligned constant grid instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

from .errors import BeatTrackingError
from .models import BeatGrid, OnsetAnalysis


@dataclass
class _TempoCurve:
    bpm: np.ndarray
    global_bpm: float
    confidence: float


def _autocorrelation(x: np.ndarray) -> np.ndarray:
    signal = np.asarray(x, dtype=np.float64)
    n = len(signal)
    if n == 0:
        return np.zeros(0)
    centered = signal - float(np.mean(signal))
    size = 1
    while size < 2 * n:
        size <<= 1
    spectrum = np.fft.rfft(centered, n=size)
    result = np.fft.irfft(spectrum * np.conj(spectrum), n=size)[:n]
    # Normalise by the number of overlapping samples so a shorter lag (faster
    # tempo) is not automatically favoured simply because it has more terms.
    return np.real(result) / np.maximum(1, n - np.arange(n))


def _score_bpm_grid(
    autocorr: np.ndarray, frame_rate: float, bpm_grid: np.ndarray
) -> np.ndarray:
    if len(autocorr) < 4:
        return np.zeros_like(bpm_grid)
    max_lag = len(autocorr) - 1
    lags = 60.0 * frame_rate / bpm_grid
    primary = np.interp(lags, np.arange(len(autocorr)), autocorr, left=0.0, right=0.0)
    secondary = np.interp(
        2.0 * lags, np.arange(len(autocorr)), autocorr, left=0.0, right=0.0
    )
    half = np.interp(
        0.5 * lags, np.arange(len(autocorr)), autocorr, left=0.0, right=0.0
    )
    # A human-like tempo prior breaks octave/triplet ties.  The half-lag term
    # is deliberately weak: a strong half-tempo term can incorrectly favour
    # 90 BPM for a 120 BPM triplet stream.
    prior = np.exp(-0.5 * (np.log2(bpm_grid / 120.0) / 0.75) ** 2)
    scores = (primary + 0.30 * secondary + 0.05 * half) * (0.25 + 0.75 * prior)
    scores[lags > max_lag] = -np.inf
    return scores


def estimate_tempo_curve(
    envelope: np.ndarray,
    frame_rate: float,
    *,
    duration_s: float | None = None,
    bpm_min: float = 45.0,
    bpm_max: float = 220.0,
    window_s: float = 5.0,
    hop_s: float = 0.5,
) -> _TempoCurve:
    """Estimate a smooth local tempo curve from autocorrelation."""
    env = np.asarray(envelope, dtype=np.float64)
    if env.ndim != 1 or len(env) < 4:
        raise BeatTrackingError("起音包络过短，无法估计速度")
    env = np.maximum(env, 0.0)
    bpm_grid = np.arange(float(bpm_min), float(bpm_max) + 0.01, 1.0, dtype=np.float64)
    global_ac = _autocorrelation(env)
    global_scores = _score_bpm_grid(global_ac, frame_rate, bpm_grid)
    if not np.isfinite(global_scores).any():
        raise BeatTrackingError("无法从起音包络估计 BPM：没有可用速度候选")
    global_index = int(np.nanargmax(global_scores))
    global_bpm = float(bpm_grid[global_index])
    n = len(env)
    win = max(8, int(round(window_s * frame_rate)))
    hop = max(1, int(round(hop_s * frame_rate)))
    if n <= win or duration_s is not None and duration_s < 3.0:
        return _TempoCurve(
            bpm=np.full(n, global_bpm, dtype=np.float32),
            global_bpm=global_bpm,
            confidence=0.4,
        )
    # Score a tempo candidate at every anchor, including bounded edge windows.
    # The Viterbi pass below enforces a smooth tempo trajectory; picking each
    # window independently caused 110↔73 BPM metrical-level jumps.
    anchors = list(range(0, n, hop))
    score_rows: list[np.ndarray] = []
    allowed = np.abs(np.log2(bpm_grid / max(global_bpm, 1e-6))) <= 0.55
    for anchor in anchors:
        left = min(max(0, anchor - win // 2), max(0, n - win))
        right = min(n, anchor + win // 2)
        segment = env[left:right]
        if len(segment) < max(8, int(win * 0.35)):
            scores = global_scores.copy()
        else:
            scores = _score_bpm_grid(
                _autocorrelation(segment), frame_rate, bpm_grid
            ).copy()
        scores = np.where(allowed, scores, -np.inf)
        if not np.isfinite(scores).any():
            scores = global_scores.copy()
        score_rows.append(scores)
    score_matrix = np.asarray(score_rows, dtype=np.float64)
    dp = np.full_like(score_matrix, -np.inf)
    back = np.zeros(score_matrix.shape, dtype=np.int64)
    dp[0] = score_matrix[0]
    log2_bpm = np.log2(bpm_grid)
    jump_penalty = 0.10
    for index in range(1, len(anchors)):
        delta = log2_bpm[None, :] - log2_bpm[:, None]
        transition = dp[index - 1][:, None] - jump_penalty * delta**2
        previous = np.argmax(transition, axis=0)
        dp[index] = score_matrix[index] + transition[
            previous, np.arange(len(bpm_grid))
        ]
        back[index] = previous
    state = int(np.argmax(dp[-1]))
    path = [state]
    for index in range(len(anchors) - 1, 0, -1):
        state = int(back[index, state])
        path.append(state)
    path.reverse()
    local = bpm_grid[np.asarray(path, dtype=np.int64)].astype(np.float32)
    anchor_frames = np.asarray(anchors, dtype=np.float64)
    bpm_per_frame = np.interp(
        np.arange(n, dtype=np.float64), anchor_frames, local
    ).astype(np.float32)
    # A global outlier can occur in tiny windows; limit implausible frame-to-frame
    # jumps.  This only regularises the tempo suggestion, not the beat positions.
    bpm_per_frame = np.clip(bpm_per_frame, bpm_min, bpm_max)
    spread = float(np.std(local) / max(np.mean(local), 1e-6))
    confidence = float(np.clip(0.75 - 0.5 * spread, 0.2, 0.9))
    return _TempoCurve(bpm=bpm_per_frame, global_bpm=global_bpm, confidence=confidence)


def _dp_beat_track(
    envelope: np.ndarray,
    frame_rate: float,
    local_bpm: np.ndarray,
    *,
    tightness: float = 70.0,
    bpm_min: float = 45.0,
    bpm_max: float = 220.0,
    return_score: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Dynamic-programming beat placement with time-varying period penalty."""
    env = np.asarray(envelope, dtype=np.float64)
    n = len(env)
    if n < 4:
        empty = np.array([], dtype=np.int64)
        return (empty, -float("inf")) if return_score else empty
    min_period_frames = max(2, int(np.floor(60.0 * frame_rate / bpm_max)))
    max_period_frames = max(min_period_frames + 1, int(np.ceil(60.0 * frame_rate / bpm_min)))
    period_frames = 60.0 * frame_rate / np.clip(local_bpm.astype(np.float64), 1.0, 500.0)
    scores = np.full(n, -np.inf, dtype=np.float64)
    back = np.full(n, -1, dtype=np.int64)
    for frame in range(n):
        low_prev = max(0, frame - max_period_frames)
        high_prev = frame - min_period_frames
        start_score = env[frame]
        if high_prev <= low_prev:
            scores[frame] = start_score
            continue
        previous = np.arange(low_prev, high_prev + 1, dtype=np.int64)
        lags = (frame - previous).astype(np.float64)
        penalty = float(tightness) * np.log(lags / period_frames[frame]) ** 2
        transition = scores[previous] - penalty
        best_local = int(np.argmax(transition))
        best_value = float(transition[best_local])
        if best_value > 1e-9:
            scores[frame] = start_score + best_value
            back[frame] = int(previous[best_local])
        else:
            scores[frame] = start_score
    if not np.isfinite(scores).any():
        empty = np.array([], dtype=np.int64)
        return (empty, -float("inf")) if return_score else empty
    end = int(np.argmax(scores))
    path: list[int] = []
    while end >= 0:
        path.append(end)
        end = int(back[end])
    path.reverse()
    # Drop duplicate/too-close frames from an unexpected transition.
    min_gap = max(1, int(round(0.5 * min_period_frames)))
    cleaned: list[int] = []
    for frame in path:
        if not cleaned or frame - cleaned[-1] >= min_gap:
            cleaned.append(frame)
    path_array = np.asarray(cleaned, dtype=np.int64)
    if return_score:
        return path_array, float(scores[end])
    return path_array


def _extend_beats(
    times: np.ndarray, duration_s: float
) -> np.ndarray:
    if len(times) == 0:
        return times
    beats = [float(item) for item in times if 0.0 <= item <= duration_s]
    if not beats:
        return np.array([], dtype=np.float64)
    if len(beats) >= 2:
        head_period = float(np.median(np.diff(beats[: min(len(beats), 5)])))
        tail_period = float(np.median(np.diff(beats[max(0, len(beats) - 5) :])))
    else:
        head_period = tail_period = 0.5
    head_period = float(np.clip(head_period, 0.2, 2.0))
    tail_period = float(np.clip(tail_period, 0.2, 2.0))
    guard = 0
    while beats[0] - head_period >= -1e-6 and guard < 10000:
        beats.insert(0, beats[0] - head_period)
        guard += 1
    guard = 0
    while beats[-1] + tail_period <= duration_s + 1e-6 and guard < 10000:
        beats.append(beats[-1] + tail_period)
        guard += 1
    return np.asarray(beats, dtype=np.float64)


def _refine_to_onsets(
    beat_times: np.ndarray, onset_times: np.ndarray, tolerance_s: float = 0.04
) -> np.ndarray:
    if len(beat_times) == 0 or len(onset_times) == 0:
        return beat_times
    onsets = np.sort(np.asarray(onset_times, dtype=np.float64))
    positions = np.searchsorted(onsets, beat_times)
    refined: list[float] = []
    for beat, pos in zip(beat_times, positions):
        candidates = []
        if pos < len(onsets):
            candidates.append(float(onsets[pos]))
        if pos > 0:
            candidates.append(float(onsets[pos - 1]))
        if candidates:
            nearest = min(candidates, key=lambda value: abs(value - beat))
            if abs(nearest - beat) <= tolerance_s:
                beat = nearest
        refined.append(float(beat))
    cleaned: list[float] = []
    for value in refined:
        if not cleaned or value > cleaned[-1] + 0.03:
            cleaned.append(value)
        elif cleaned:
            cleaned[-1] = value
    return np.asarray(cleaned, dtype=np.float64)


def _low_frequency_onset(
    samples: np.ndarray,
    sample_rate: int,
    hop_length: int,
    n_frames: int,
    cutoff_hz: float = 250.0,
) -> np.ndarray:
    import librosa

    stft = np.abs(
        librosa.stft(
            np.asarray(samples, dtype=np.float32),
            n_fft=2048,
            hop_length=int(hop_length),
            center=True,
        )
    )
    freqs = librosa.fft_frequencies(sr=int(sample_rate), n_fft=2048)
    mask = freqs <= cutoff_hz
    low = stft[mask].sum(axis=0)
    difference = np.diff(low, prepend=0.0)
    result = np.maximum(difference, 0.0).astype(np.float32)
    if len(result) < n_frames:
        result = np.pad(result, (0, n_frames - len(result)))
    return result[:n_frames]


def _estimate_downbeats(
    beat_times: np.ndarray,
    low_onset: np.ndarray | None,
    frame_rate: float,
) -> tuple[np.ndarray, int | None, float]:
    if low_onset is None or len(beat_times) < 8 or len(low_onset) == 0:
        return np.array([], dtype=float), None, 0.0
    indices = np.clip(np.round(beat_times * frame_rate).astype(int), 0, len(low_onset) - 1)
    values = np.asarray(low_onset, dtype=np.float64)[indices]
    if float(np.std(values)) < 1e-6:
        return np.array([], dtype=float), None, 0.0
    mean_value = float(np.mean(values))
    std_value = float(np.std(values))
    best: tuple[float, int, int] | None = None
    for meter in (3, 4):
        for phase in range(meter):
            chosen = np.arange(phase, len(values), meter)
            if len(chosen) < 2:
                continue
            # Accent relative to all other beats, not absolute loudness.
            score = float(np.mean(values[chosen]) - np.mean(np.delete(values, chosen)))
            if best is None or score > best[0]:
                best = (score, meter, phase)
    if best is None:
        return np.array([], dtype=float), None, 0.0
    score, meter, phase = best
    normalized = score / max(std_value * 2.0, 1e-6)
    if normalized < 0.16:
        return np.array([], dtype=float), None, float(np.clip(normalized, 0.0, 0.15))
    downbeats = beat_times[phase::meter]
    return downbeats, meter, float(np.clip(normalized, 0.0, 1.0))


def _manual_grid(
    bpm: float,
    duration_s: float,
    envelope: np.ndarray,
    frame_rate: float,
) -> np.ndarray:
    if bpm <= 0:
        raise BeatTrackingError("manual_bpm 必须为正")
    period = 60.0 / bpm
    if duration_s < period:
        phases = np.array([0.0])
    else:
        resolution = min(0.005, period / 40.0)
        phases = np.arange(0.0, period, resolution)
    best_phase = 0.0
    best_score = -np.inf
    for phase in phases:
        grid = np.arange(phase, duration_s + 1e-9, period)
        if len(grid) == 0:
            continue
        frames = np.clip(np.round(grid * frame_rate).astype(int), 0, len(envelope) - 1)
        score = float(np.mean(envelope[frames]))
        if score > best_score:
            best_score = score
            best_phase = float(phase)
    # Extend a little before phase and after duration only when inside bounds.
    first = best_phase
    while first - period >= 0:
        first -= period
    beats = np.arange(first, duration_s + 1e-9, period)
    return beats


def track_beats(
    onset_analysis: OnsetAnalysis,
    duration_s: float,
    *,
    manual_bpm: float | None = None,
    samples: np.ndarray | None = None,
    sample_rate: int | None = None,
    onset_for_tracking: np.ndarray | None = None,
    tightness: float = 70.0,
) -> BeatGrid:
    """Estimate beats, a tempo curve and (when confident) downbeats."""
    try:
        if duration_s <= 0:
            raise BeatTrackingError("duration_s 必须为正")
        times = np.asarray(onset_analysis.times, dtype=np.float64)
        if len(times) < 2:
            raise BeatTrackingError("起音包络帧数不足")
        step = float(np.median(np.diff(times)))
        if step <= 0:
            raise BeatTrackingError("起音包络时间轴无效")
        frame_rate = 1.0 / step
        source_env = (
            np.asarray(onset_for_tracking, dtype=np.float32)
            if onset_for_tracking is not None
            else np.asarray(onset_analysis.envelope, dtype=np.float32)
        )
        if len(source_env) != len(times):
            raise BeatTrackingError("onset_for_tracking 与时间轴长度不一致")
        n_grid = max(4, int(np.ceil(duration_s * frame_rate)))
        grid = np.arange(n_grid, dtype=np.float64) * step
        raw_envelope = np.interp(grid, times, source_env, left=0.0, right=0.0).astype(np.float64)
        if float(np.max(raw_envelope)) <= 1e-9:
            if manual_bpm is None:
                raise BeatTrackingError("起音包络为静音，无法自动跟踪节拍")
            tempo_envelope = np.zeros_like(raw_envelope)
        else:
            reference = float(np.percentile(raw_envelope, 99.0))
            tempo_envelope = (
                np.clip(raw_envelope / reference, 0.0, 1.5)
                if reference > 0
                else raw_envelope
            )
        # Tempo estimation uses the sharp un-smoothed envelope; smoothing is
        # only for stable placement in the DP.  Smoothing first changes the
        # autocorrelation enough to select 73.3 instead of 110 BPM on a
        # syncopated pattern.
        envelope = gaussian_filter1d(tempo_envelope, sigma=0.8, mode="nearest")

        if manual_bpm is not None:
            if not 20.0 <= float(manual_bpm) <= 400.0:
                raise BeatTrackingError("manual_bpm 必须在 [20, 400]")
            beat_times = _manual_grid(float(manual_bpm), duration_s, envelope, frame_rate)
            global_bpm = float(manual_bpm)
            steady = True
            confidence = float(
                np.clip(0.4 + 0.5 * float(np.mean(envelope[np.clip(np.round(beat_times * frame_rate).astype(int), 0, len(envelope)-1)])), 0.0, 1.0)
            ) if len(beat_times) else 0.2
            tempo_map = [(0.0, float(manual_bpm))]
            source = "manual_bpm_phase_aligned"
        else:
            curve = estimate_tempo_curve(
                tempo_envelope, frame_rate, duration_s=duration_s
            )
            placement_envelope = np.clip(envelope, 0.0, 1.5) ** 2
            beat_frames = _dp_beat_track(
                placement_envelope, frame_rate, curve.bpm, tightness=tightness
            )
            if len(beat_frames) == 0:
                raise BeatTrackingError("DP 节拍跟踪没有产生任何拍点")
            beat_times = beat_frames.astype(np.float64) * step
            beat_times = _refine_to_onsets(beat_times, onset_analysis.onset_times)
            beat_times = _extend_beats(beat_times, duration_s)
            global_bpm = float(curve.global_bpm)
            intervals = np.diff(beat_times) if len(beat_times) > 1 else np.array([60.0 / global_bpm])
            median_interval = float(np.median(intervals)) if len(intervals) else 60.0 / global_bpm
            global_bpm = 60.0 / median_interval
            if len(beat_times) >= 6:
                idx = np.arange(len(beat_times), dtype=np.float64)
                slope, intercept = np.polyfit(idx, beat_times, 1)
                residual = float(np.max(np.abs(beat_times - (slope * idx + intercept))))
                iqr_ratio = (
                    float(np.percentile(intervals, 95) / max(np.percentile(intervals, 5), 1e-6))
                    if len(intervals) >= 4
                    else 1.0
                )
                steady = residual < max(0.035, 0.065 * median_interval) and iqr_ratio < 1.13
            else:
                steady = True
            if steady:
                tempo_map = [(0.0, float(global_bpm))]
            else:
                # Tempo for each inter-beat interval, lightly median-smoothed.
                raw_bpm = 60.0 / np.maximum(intervals, 1e-6)
                if len(raw_bpm) >= 3:
                    smooth_bpm = median_filter(raw_bpm, size=3, mode="nearest")
                else:
                    smooth_bpm = raw_bpm
                tempo_map = [
                    (float(beat_times[index]), float(value))
                    for index, value in enumerate(smooth_bpm)
                ]
                if tempo_map:
                    tempo_map.append((float(beat_times[-1]), float(smooth_bpm[-1])))
            source = "autocorrelation_tempo_curve+dp"
            confidence = float(
                np.clip(
                    0.25 + 0.55 * float(np.mean(envelope[np.clip(np.round(beat_times * frame_rate).astype(int), 0, len(envelope)-1)]))
                    + 0.20 * curve.confidence,
                    0.0,
                    1.0,
                )
            )

        beat_times = np.asarray(beat_times, dtype=np.float64)
        if len(beat_times):
            keep = (beat_times >= -1e-9) & (beat_times <= duration_s + 1e-9)
            beat_times = np.clip(beat_times[keep], 0.0, duration_s)
            beat_times = np.unique(np.round(beat_times, 6))
            if len(beat_times) > 1:
                good = np.concatenate([[True], np.diff(beat_times) > 0.03])
                beat_times = beat_times[good]
        low_onset = None
        low_onset_error: str | None = None
        if samples is not None and sample_rate is not None:
            hop_length = max(1, int(round(step * sample_rate)))
            try:
                low_onset = _low_frequency_onset(
                    np.asarray(samples, dtype=np.float32),
                    int(sample_rate),
                    hop_length,
                    n_grid,
                )
            except Exception as exc:
                low_onset = None
                low_onset_error = f"{type(exc).__name__}: {exc}"
        downbeats, meter, downbeat_conf = _estimate_downbeats(
            beat_times, low_onset, frame_rate
        )
        intervals = np.diff(beat_times) if len(beat_times) > 1 else np.array([])
        metadata: dict[str, Any] = {
            "algorithm": source,
            "frame_rate": frame_rate,
            "manual_bpm": manual_bpm,
            "beat_count": int(len(beat_times)),
            "interval_median_s": float(np.median(intervals)) if len(intervals) else None,
            "interval_min_s": float(np.min(intervals)) if len(intervals) else None,
            "interval_max_s": float(np.max(intervals)) if len(intervals) else None,
            "steady": bool(steady),
            "tempo_map_points": len(tempo_map),
            "downbeat_source": "low_frequency_accent+phase" if low_onset is not None else "unavailable",
            "warnings": [],
        }
        if low_onset_error is not None:
            metadata["warnings"].append(
                f"低频重拍证据计算失败（不影响拍点）: {low_onset_error}"
            )
            metadata["low_frequency_error"] = low_onset_error
        if low_onset is None and len(beat_times) >= 8:
            message = "没有音频低频证据，无法可靠判断重拍/拍号"
            metadata["warning"] = message
            metadata["warnings"].append(message)
        result = BeatGrid(
            bpm=float(global_bpm),
            beat_times=np.round(beat_times, 6),
            downbeats=np.round(downbeats, 6),
            beats_per_bar=meter,
            tempo_map=[(float(t), float(b)) for t, b in tempo_map],
            steady=bool(steady),
            confidence=confidence,
            source=source,
            downbeat_confidence=downbeat_conf,
            metadata=metadata,
        )
        return result
    except BeatTrackingError:
        raise
    except Exception as exc:
        raise BeatTrackingError(f"节拍跟踪失败: {type(exc).__name__}: {exc}") from exc
