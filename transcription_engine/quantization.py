"""Optional beat-grid quantisation that preserves the unquantised note times."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .config import (
    GRID_SUBDIVISIONS,
    QUANTIZATION_STRENGTH,
    QuantizationMode,
    RhythmGrid,
    TranscriptionConfig,
)
from .errors import QuantizationError
from .models import BeatGrid, NoteEvent, QuantizationReport, QuantizedNotes

AUTO_GRID_CANDIDATES = (1, 2, 4, 3, 6)
GRID_NAMES = {1: "quarter", 2: "eighth", 3: "triplet", 4: "sixteenth", 6: "triplet"}


def seconds_to_beat_position(seconds: float, beat_times: np.ndarray) -> float:
    """Piecewise-linear seconds→continuous beat position with edge extrapolation."""
    beats = np.asarray(beat_times, dtype=np.float64)
    if len(beats) < 2:
        raise QuantizationError("至少需要两个拍点才能计算拍位置")
    if seconds <= beats[0]:
        return float((seconds - beats[0]) / max(beats[1] - beats[0], 1e-9))
    if seconds >= beats[-1]:
        return float((len(beats) - 1) + (seconds - beats[-1]) / max(beats[-1] - beats[-2], 1e-9))
    return float(np.interp(seconds, beats, np.arange(len(beats), dtype=np.float64)))


def beat_position_to_seconds(position: float, beat_times: np.ndarray) -> float:
    beats = np.asarray(beat_times, dtype=np.float64)
    if len(beats) < 2:
        raise QuantizationError("至少需要两个拍点才能把拍位置换回秒")
    if position <= 0:
        return float(beats[0] + position * (beats[1] - beats[0]))
    if position >= len(beats) - 1:
        return float(beats[-1] + (position - (len(beats) - 1)) * (beats[-1] - beats[-2]))
    return float(np.interp(position, np.arange(len(beats), dtype=np.float64), beats))


def _grid_distance(
    positions: np.ndarray, subdivision: int
) -> tuple[float, float]:
    scaled = positions * float(subdivision)
    residual = np.abs(scaled - np.round(scaled)) / float(subdivision)
    mean_distance = float(np.mean(residual))
    angles = 2.0 * np.pi * scaled
    concentration = float(np.abs(np.mean(np.exp(1j * angles))))
    return mean_distance, concentration


def choose_auto_grid(
    notes: Sequence[NoteEvent], beat_grid: BeatGrid
) -> tuple[int | None, dict[str, float], str]:
    """Choose the simplest subdivision that explains observed onset positions."""
    beats = np.asarray(beat_grid.beat_times, dtype=np.float64)
    if len(beats) < 2:
        return None, {}, "拍点不足"
    positions = np.asarray(
        [
            seconds_to_beat_position(note.start, beats)
            for note in notes
            if beats[0] - 0.02 <= note.start <= beats[-1] + 0.02
        ],
        dtype=np.float64,
    )
    if len(positions) < 3:
        return None, {}, "落在拍点范围内的音符过少，无法可靠判断节奏网格"
    scores: dict[str, float] = {}
    best_subdivision: int | None = None
    best_objective = float("inf")
    for subdivision in AUTO_GRID_CANDIDATES:
        mean_distance, concentration = _grid_distance(positions, subdivision)
        objective = mean_distance + 0.018 * float(subdivision)
        name = GRID_NAMES[subdivision]
        key = name if name not in scores else f"{name}_{subdivision}"
        scores[key] = round(objective, 6)
        if objective < best_objective:
            best_objective = objective
            best_subdivision = subdivision
    if best_subdivision is None:
        return None, scores, "没有可用节奏网格候选"
    return best_subdivision, scores, "按最小网格误差 + 细分复杂度惩罚自动选择"


def _quantize_position(
    position: float, subdivision: int, strength: float
) -> float:
    snapped = round(position * subdivision) / float(subdivision)
    return float(position + strength * (snapped - position))


def quantize_notes(
    notes: Sequence[NoteEvent],
    beat_grid: BeatGrid | None,
    config: TranscriptionConfig,
    *,
    duration_s: float | None = None,
) -> QuantizedNotes | None:
    """Create quantised copies while leaving ``notes`` untouched."""
    try:
        mode = config.quantization
        if mode is QuantizationMode.OFF:
            return None
        if mode not in QUANTIZATION_STRENGTH:
            raise QuantizationError(f"未知量化模式: {mode!r}")
        strength = QUANTIZATION_STRENGTH[mode]
        requested_grid = config.rhythm_grid.value
        if beat_grid is None or len(beat_grid.beat_times) < 2:
            report = QuantizationReport(
                requested_mode=mode.value,
                requested_grid=requested_grid,
                resolved_grid=None,
                subdivisions_per_beat=None,
                strength=strength,
                applied=False,
                notes=len(notes),
                reason="没有可靠拍点，未执行量化（原始时间保持不变）",
            )
            return QuantizedNotes(notes=[note.copy_with(flags=(*note.flags, "quantization_skipped")) for note in notes], report=report)
        beats = np.asarray(beat_grid.beat_times, dtype=np.float64)
        if config.rhythm_grid is RhythmGrid.AUTO:
            subdivision, grid_scores, reason = choose_auto_grid(notes, beat_grid)
            resolved_name = GRID_NAMES.get(subdivision) if subdivision is not None else None
        else:
            subdivision = GRID_SUBDIVISIONS[config.rhythm_grid]
            grid_scores = {}
            resolved_name = config.rhythm_grid.value
            reason = "用户显式指定节奏网格"
        if subdivision is None:
            report = QuantizationReport(
                requested_mode=mode.value,
                requested_grid=requested_grid,
                resolved_grid=None,
                subdivisions_per_beat=None,
                strength=strength,
                applied=False,
                notes=len(notes),
                reason=reason,
                grid_scores=grid_scores,
            )
            return QuantizedNotes(notes=[note.copy_with(flags=(*note.flags, "quantization_skipped")) for note in notes], report=report)
        quantized: list[NoteEvent] = []
        start_shifts_ms: list[float] = []
        skipped_collapsed = 0
        for note in notes:
            beat_start = seconds_to_beat_position(note.start, beats)
            beat_end = seconds_to_beat_position(note.end, beats)
            target_start_beat = _quantize_position(beat_start, subdivision, strength)
            target_end_beat = _quantize_position(beat_end, subdivision, strength)
            target_start = beat_position_to_seconds(target_start_beat, beats)
            target_end = beat_position_to_seconds(target_end_beat, beats)
            target_start = max(0.0, target_start)
            if duration_s is not None:
                target_end = min(target_end, max(0.0, duration_s))
            # Never collapse a genuine short/grace note into a zero-length or
            # reversed event. Leave such a note at its original raw time.
            if target_end <= target_start + 1e-5:
                skipped_collapsed += 1
                quantized.append(
                    note.copy_with(flags=(*note.flags, "quantized", "quantization_collapse_skipped"))
                )
                continue
            start_shifts_ms.append(abs(target_start - note.start) * 1000.0)
            quantized.append(
                note.copy_with(
                    start=float(target_start),
                    end=float(target_end),
                    flags=(*note.flags, "quantized"),
                )
            )
        report = QuantizationReport(
            requested_mode=mode.value,
            requested_grid=requested_grid,
            resolved_grid=resolved_name,
            subdivisions_per_beat=int(subdivision),
            strength=float(strength),
            applied=True,
            mean_abs_start_shift_ms=(
                float(np.mean(start_shifts_ms)) if start_shifts_ms else 0.0
            ),
            max_abs_start_shift_ms=(
                float(np.max(start_shifts_ms)) if start_shifts_ms else 0.0
            ),
            notes=len(quantized),
            reason=reason + (f"；{skipped_collapsed} 个过短音符保留原始时间" if skipped_collapsed else ""),
            grid_scores=grid_scores,
        )
        return QuantizedNotes(notes=quantized, report=report)
    except QuantizationError:
        raise
    except Exception as exc:
        raise QuantizationError(
            f"节奏网格量化失败: {type(exc).__name__}: {exc}"
        ) from exc
