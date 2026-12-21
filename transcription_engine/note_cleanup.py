"""Conservative post-processing for likely spurious notes.

The cleanup stage never changes note timing, velocity or pitch, and it never
touches the raw note list / raw MIDI.  It only creates an additional cleaned
copy.  Decisions combine several weak signals (confidence margin, CQT
fundamental energy, pitch-specific onset evidence and voice continuity) instead
of raising the global confidence threshold.  Suspect notes are flagged even
when they are kept; only notes with strong combined evidence are removed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .config import CleanupMode, TranscriptionConfig
from .models import (
    MIDI_LOW,
    MIDI_PITCH_COUNT,
    NoteEvent,
    OnsetAnalysis,
)
from .polyphonic_analysis import OVERTONE_RATIOS

# Semitone offsets for equal-tempered approximations of harmonics 2..6.
_HARMONIC_SEMITONE_DELTAS = {2: 12, 3: 19, 4: 24, 5: 28, 6: 31}
_CODE_PREFIX = "suspect_"
_CODE_LOW_CONF = "suspect_low_confidence_isolated"
_CODE_OVERTONE = "suspect_overtone_weak_fundamental"
_CODE_SHORT = "suspect_short_no_onset"
_CODE_CONTINUITY = "suspect_continuity_gap"


@dataclass
class NoteCleanupFeatures:
    """All audio/layout evidence used to judge one detected note."""

    index: int
    note: NoteEvent
    duration: float
    confidence_margin: float
    frame_only: bool
    possible_overtone_kept: bool
    relative_energy: float | None
    local_contrast: float | None
    energy_rise: float | None
    audio_onset_support: float | None
    pitch_onset_activation: float | None
    weak_attack: bool
    weak_fundamental: bool
    short_light: bool
    short_medium: bool
    low_light: bool
    low_medium: bool
    low_diagnostic: bool
    isolated: bool
    continuity_break: bool
    continuity_detail: dict[str, Any] | None
    overtone_detail: dict[str, Any] | None
    harm_multiplier: float | None
    flagged_codes: tuple[str, ...] = ()


@dataclass
class CleanupResult:
    notes: list[NoteEvent]
    report: "CleanupReport"


@dataclass
class CleanupReport:
    mode: str
    applied: bool
    before_count: int
    after_count: int
    removed_count: int
    suspect_marked_count: int
    filtered_notes: list[dict[str, Any]] = field(default_factory=list)
    marked_notes: list[dict[str, Any]] = field(default_factory=list)
    removed_by_code: dict[str, int] = field(default_factory=dict)
    marked_by_code: dict[str, int] = field(default_factory=dict)
    thresholds: dict[str, Any] = field(default_factory=dict)
    note: str = (
        "清理只作用于单独导出的清理版；原始音符列表与 raw.mid 保持不变，"
        "所有音符起止时间不做修改。疑似但证据不足的音符只加诊断标记，不删除。"
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "applied": bool(self.applied),
            "before_count": int(self.before_count),
            "after_count": int(self.after_count),
            "removed_count": int(self.removed_count),
            "suspect_marked_count": int(self.suspect_marked_count),
            "removed_by_code": dict(self.removed_by_code),
            "marked_by_code": dict(self.marked_by_code),
            "thresholds": dict(self.thresholds),
            "filtered_notes": [dict(item) for item in self.filtered_notes],
            "marked_notes": [dict(item) for item in self.marked_notes],
            "note": self.note,
        }


def _round_or_none(value: float | None, digits: int = 4) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def _sufficient_audio_evidence(
    fundamental_energy: np.ndarray | None,
    energy_times: np.ndarray | None,
    pitch_onset_activations: np.ndarray | None,
    pitch_times: np.ndarray | None,
) -> bool:
    """Fail-closed check: removal needs both CQT fundamental and pitch-onset grids.

    This is a safety gate only.  It does not alter any threshold or removal
    rule: when the expected evidence grids are present and valid, the existing
    Phase-2 logic runs unchanged.  When either grid is missing, empty,
    mis-shaped or non-finite, the note is retained and only flagged suspect.
    """

    for grid, axis in (
        (fundamental_energy, energy_times),
        (pitch_onset_activations, pitch_times),
    ):
        if grid is None or axis is None:
            return False
        try:
            values = np.asarray(grid)
            times = np.asarray(axis)
        except Exception:
            return False
        if values.ndim != 2 or times.ndim != 1 or len(times) == 0:
            return False
        if values.shape != (len(times), MIDI_PITCH_COUNT):
            return False
        if not bool(np.isfinite(values).all()) or not bool(np.isfinite(times).all()):
            return False
    return True


def _feature_row(
    index: int,
    note: NoteEvent,
    notes: Sequence[NoteEvent],
    *,
    confidence_threshold: float,
    min_duration_s: float,
    fundamental_energy: np.ndarray | None,
    energy_times: np.ndarray | None,
    pitch_onset_activations: np.ndarray | None,
    pitch_times: np.ndarray | None,
    notes_by_pitch: dict[int, list[int]],
    voice_neighbors: dict[int, tuple[int | None, int | None]],
    onset_times_sorted: np.ndarray | None,
    onset_strengths_sorted: np.ndarray | None,
) -> NoteCleanupFeatures:
    duration = float(note.end - note.start)
    margin = float(note.confidence - confidence_threshold)
    frame_only = "frame_only" in note.flags
    possible_overtone_kept = "possible_overtone_kept" in note.flags
    column = int(note.pitch) - MIDI_LOW

    relative_energy: float | None = None
    local_contrast: float | None = None
    energy_rise: float | None = None
    energy_ok = (
        fundamental_energy is not None
        and energy_times is not None
        and len(energy_times) > 0
        and len(fundamental_energy) == len(energy_times)
        and 0 <= column < MIDI_PITCH_COUNT
    )
    if energy_ok:
        energy = np.asarray(fundamental_energy, dtype=np.float32)
        times = np.asarray(energy_times, dtype=np.float64)
        frame_peak = np.max(energy, axis=1)
        window_end = min(note.end, note.start + min(0.14, max(0.06, duration)))
        mask = (times >= note.start - 0.005) & (times < window_end)
        if not mask.any():
            nearest = int(np.argmin(np.abs(times - note.start)))
            mask = np.zeros(len(times), dtype=bool)
            mask[nearest] = True
        candidate_energy = float(np.mean(energy[mask, column]))
        peak_mean = float(np.mean(frame_peak[mask]))
        if peak_mean > 1e-9:
            relative_energy = candidate_energy / peak_mean
        neighbor_columns = [
            column + offset
            for offset in (-3, -2, -1, 1, 2, 3)
            if 0 <= column + offset < MIDI_PITCH_COUNT
        ]
        if neighbor_columns:
            neighbor_mean = float(np.mean(energy[np.ix_(mask, neighbor_columns)]))
            if neighbor_mean > 1e-9:
                local_contrast = candidate_energy / neighbor_mean
        before = (times >= note.start - 0.075) & (times < note.start)
        after = (times >= note.start) & (times < min(note.end, note.start + 0.075))
        if before.any() and after.any():
            before_energy = float(np.mean(energy[before, column]))
            after_energy = float(np.mean(energy[after, column]))
            if before_energy > 1e-9:
                energy_rise = after_energy / before_energy
            elif after_energy > 1e-9:
                energy_rise = 10.0
            else:
                energy_rise = 0.0

    audio_onset_support: float | None = None
    if (
        onset_times_sorted is not None
        and onset_strengths_sorted is not None
        and len(onset_times_sorted)
    ):
        position = int(np.argmin(np.abs(onset_times_sorted - note.start)))
        distance = abs(float(onset_times_sorted[position]) - note.start)
        audio_onset_support = (
            float(onset_strengths_sorted[position]) if distance <= 0.045 else 0.0
        )

    pitch_onset_activation: float | None = None
    if (
        pitch_onset_activations is not None
        and pitch_times is not None
        and len(pitch_times) > 0
        and len(pitch_onset_activations) == len(pitch_times)
        and 0 <= column < MIDI_PITCH_COUNT
    ):
        activation = np.asarray(pitch_onset_activations, dtype=np.float32)
        times = np.asarray(pitch_times, dtype=np.float64)
        mask = (times >= note.start - 0.06) & (times <= note.start + 0.05)
        if mask.any():
            pitch_onset_activation = float(np.max(activation[mask, column]))

    # Missing / very weak onset evidence for this specific pitch.  The audio
    # envelope is shared by simultaneous notes, so pitch-specific activation is
    # required when available; snapping can raise ``note.onset_strength`` due
    # to another note's attack.
    if pitch_onset_activation is not None:
        weak_attack = bool(
            (pitch_onset_activation < 0.52 and (note.onset_strength < 0.60 or frame_only))
            or (note.onset_strength < 0.45 and pitch_onset_activation < 0.55)
        )
    else:
        weak_attack = bool(note.onset_strength < 0.45)

    # Weak CQT fundamental support: low energy relative to the frame peak and
    # no clear energy rise at the note start.  A real quiet note usually has a
    # clear rise even when its absolute level is low.
    weak_fundamental = bool(
        relative_energy is not None
        and relative_energy < 0.25
        and (energy_rise is None or energy_rise < 1.35)
    )

    short_light_limit = max(0.065, min(0.12, 1.6 * min_duration_s))
    short_medium_limit = max(0.10, min(0.18, 3.0 * min_duration_s))
    short_light = duration <= short_light_limit
    short_medium = duration <= short_medium_limit
    low_light = margin <= 0.06
    low_medium = margin <= 0.12
    low_diagnostic = margin <= 0.12

    # Isolation: no same-pitch note overlapping or within 0.15 s on either side.
    isolated = True
    for other_index in notes_by_pitch.get(note.pitch, ()):
        if other_index == index:
            continue
        other = notes[other_index]
        if not (other.end <= note.start - 0.15 or other.start >= note.end + 0.15):
            isolated = False
            break

    # Continuity: this note is a large pitch outlier inside one voice while the
    # surrounding notes in that voice are close to each other.
    continuity_break = False
    continuity_detail: dict[str, Any] | None = None
    prev_index, next_index = voice_neighbors.get(index, (None, None))
    if prev_index is not None and next_index is not None:
        previous = notes[prev_index]
        following = notes[next_index]
        gap_before = note.start - previous.end
        gap_after = following.start - note.end
        leap_in = abs(note.pitch - previous.pitch)
        leap_out = abs(note.pitch - following.pitch)
        bridge = abs(following.pitch - previous.pitch)
        if (
            previous.start < note.start
            and following.start > note.start
            and gap_before <= 1.0
            and gap_after <= 1.0
            and (
                (leap_in >= 7 and leap_out >= 7 and bridge <= max(4, 0.5 * min(leap_in, leap_out)))
                or (leap_in >= 12 and leap_out >= 12)
            )
        ):
            continuity_break = True
            continuity_detail = {
                "previous_pitch": int(previous.pitch),
                "next_pitch": int(following.pitch),
                "previous_start": round(previous.start, 4),
                "next_start": round(following.start, 4),
                "leap_in_semitones": int(leap_in),
                "leap_out_semitones": int(leap_out),
                "bridge_semitones": int(bridge),
                "gap_before_s": round(float(gap_before), 4),
                "gap_after_s": round(float(gap_after), 4),
            }

    # Nearest lower simultaneous note forming a 2..6 harmonic interval.
    overtone_detail: dict[str, Any] | None = None
    harm_multiplier: float | None = None
    if energy_ok and 0 <= column < MIDI_PITCH_COUNT:
        best: tuple[int, int, float] | None = None
        for ratio, semitones in _HARMONIC_SEMITONE_DELTAS.items():
            lower_pitch = note.pitch - semitones
            for lower_index in notes_by_pitch.get(lower_pitch, ()):
                if lower_index == index:
                    continue
                lower = notes[lower_index]
                ratio_float = 2.0 ** (semitones / 12.0)
                if ratio not in OVERTONE_RATIOS or abs(ratio_float - ratio) / ratio > 0.03:
                    continue
                if lower.start > note.start + 0.04:
                    continue
                if lower.end <= note.start + 0.015:
                    continue
                score = float(semitones) + 20.0 * max(0.0, note.start - lower.start)
                if best is None or score < best[2]:
                    best = (lower_index, ratio, score)
        if best is not None:
            lower_index, ratio, _ = best
            lower = notes[lower_index]
            energy = np.asarray(fundamental_energy, dtype=np.float32)
            times = np.asarray(energy_times, dtype=np.float64)
            window_end = min(note.end, note.start + 0.14)
            mask = (times >= note.start - 0.005) & (times < window_end)
            if not mask.any():
                nearest = int(np.argmin(np.abs(times - note.start)))
                mask = np.zeros(len(times), dtype=bool)
                mask[nearest] = True
            lower_column = int(lower.pitch) - MIDI_LOW
            candidate_energy = float(np.mean(energy[mask, column]))
            lower_energy = float(np.mean(energy[mask, lower_column]))
            energy_ratio = candidate_energy / lower_energy if lower_energy > 1e-9 else None
            threshold = 1.05 / float(ratio)
            starts_together = abs(note.start - lower.start) <= 0.04
            independent_attack = bool(
                not starts_together and energy_rise is not None and energy_rise > 1.20
            )
            if energy_ratio is not None and threshold > 0:
                harm_multiplier = energy_ratio / threshold
            overtone_detail = {
                "lower_pitch": int(lower.pitch),
                "harmonic_ratio": int(ratio),
                "cqt_energy_ratio": _round_or_none(energy_ratio, 4),
                "existing_keep_threshold": round(threshold, 4),
                "threshold_multiplier": _round_or_none(harm_multiplier, 3),
                "independent_attack": independent_attack,
                "starts_together": bool(starts_together),
            }

    # Diagnostic suspect flags (broader than removal; kept notes get these
    # flags in notes_cleaned.json / notes_cleaned.csv and cleanup_report.json).
    flags: list[str] = []
    if (
        low_diagnostic
        and isolated
        and weak_attack
        and (weak_fundamental or short_medium or frame_only)
    ):
        flags.append(_CODE_LOW_CONF)
    if (
        overtone_detail is not None
        and not overtone_detail["independent_attack"]
        and harm_multiplier is not None
        and harm_multiplier < 2.0
        and (
            possible_overtone_kept
            or low_diagnostic
            or weak_attack
            or short_medium
            or weak_fundamental
        )
    ):
        flags.append(_CODE_OVERTONE)
    if short_medium and weak_attack and (low_medium or weak_fundamental or frame_only):
        flags.append(_CODE_SHORT)
    if continuity_break and (weak_attack or weak_fundamental or low_medium):
        flags.append(_CODE_CONTINUITY)

    return NoteCleanupFeatures(
        index=index,
        note=note,
        duration=duration,
        confidence_margin=margin,
        frame_only=frame_only,
        possible_overtone_kept=possible_overtone_kept,
        relative_energy=relative_energy,
        local_contrast=local_contrast,
        energy_rise=energy_rise,
        audio_onset_support=audio_onset_support,
        pitch_onset_activation=pitch_onset_activation,
        weak_attack=weak_attack,
        weak_fundamental=weak_fundamental,
        short_light=short_light,
        short_medium=short_medium,
        low_light=low_light,
        low_medium=low_medium,
        low_diagnostic=low_diagnostic,
        isolated=isolated,
        continuity_break=continuity_break,
        continuity_detail=continuity_detail,
        overtone_detail=overtone_detail,
        harm_multiplier=harm_multiplier,
        flagged_codes=tuple(flags),
    )


def _removal_codes(feature: NoteCleanupFeatures, mode: CleanupMode) -> list[str]:
    """Apply mode-specific, multi-evidence removal rules."""
    if mode is CleanupMode.OFF:
        return []
    light = mode is CleanupMode.LIGHT
    low = feature.low_light if light else feature.low_medium
    short = feature.short_light if light else feature.short_medium
    weak_attack = feature.weak_attack
    weak_fund = feature.weak_fundamental
    frame = feature.frame_only
    codes: list[str] = []

    # 1. Low-confidence isolated note.
    if light:
        remove_low_conf = (
            low
            and feature.isolated
            and weak_attack
            and (feature.short_light or (frame and weak_fund))
        )
    else:
        remove_low_conf = (
            feature.low_medium
            and feature.isolated
            and weak_attack
            and weak_fund
            and (feature.short_medium or frame or feature.low_light)
        )
    if remove_low_conf:
        codes.append(_CODE_LOW_CONF)

    # 2. Overtone without enough fundamental support.
    overtone = feature.overtone_detail
    multiplier = feature.harm_multiplier
    remove_overtone = False
    if (
        overtone is not None
        and not overtone["independent_attack"]
        and multiplier is not None
    ):
        if light:
            remove_overtone = bool(
                multiplier < 1.15
                and feature.low_light
                and weak_attack
                and (feature.short_light or (frame and weak_fund))
            )
        else:
            remove_overtone = bool(
                multiplier < 1.8
                and (
                    (
                        weak_attack
                        and (feature.short_medium or frame)
                        and (feature.low_medium or weak_fund)
                    )
                    or (
                        multiplier < 1.35
                        and feature.short_medium
                        and feature.confidence_margin <= 0.22
                        and feature.note.onset_strength < 0.90
                        and (
                            feature.pitch_onset_activation is None
                            or feature.pitch_onset_activation < 0.88
                        )
                        and feature.note.confidence <= 0.75
                    )
                    or (
                        feature.possible_overtone_kept
                        and feature.duration <= 0.45
                        and (
                            feature.pitch_onset_activation is not None
                            and feature.pitch_onset_activation < 0.70
                        )
                        and feature.confidence_margin <= 0.20
                        and multiplier < 1.85
                    )
                )
            )
    if remove_overtone:
        codes.append(_CODE_OVERTONE)

    # 3. Extremely short note without an obvious attack.
    if light:
        remove_short = bool(
            feature.short_light
            and weak_attack
            and (feature.low_light or weak_fund)
            and (weak_fund or (frame and feature.low_light))
        )
    else:
        remove_short = bool(
            feature.short_medium
            and weak_attack
            and (weak_fund or feature.low_medium or frame)
            and (feature.low_medium or weak_fund)
        )
    if remove_short:
        codes.append(_CODE_SHORT)

    # 4. Continuity outlier within a voice lacking audio evidence.
    if feature.continuity_break:
        if light:
            remove_continuity = bool(
                feature.low_light
                and weak_attack
                and (weak_fund or (frame and feature.short_light))
                and (feature.short_light or frame)
            )
        else:
            remove_continuity = bool(
                feature.low_medium
                and weak_attack
                and (weak_fund or feature.short_medium or frame)
                and (feature.low_light or weak_fund)
            )
        if remove_continuity:
            codes.append(_CODE_CONTINUITY)
    return codes


def _reason_text(codes: Sequence[str], feature: NoteCleanupFeatures, mode: CleanupMode) -> str:
    note = feature.note
    parts: list[str] = []
    energy_text = (
        f"{feature.relative_energy:.3f}"
        if feature.relative_energy is not None
        else "无数据"
    )
    rise_text = (
        f"{feature.energy_rise:.2f}×"
        if feature.energy_rise is not None
        else "无上升"
    )
    onset_text = f"{note.onset_strength:.2f}"
    pitch_onset_text = (
        f"{feature.pitch_onset_activation:.2f}"
        if feature.pitch_onset_activation is not None
        else "无数据"
    )
    if _CODE_LOW_CONF in codes:
        parts.append(
            f"置信度较低且孤立：置信度 {note.confidence:.3f}"
            f"（阈值余量 {feature.confidence_margin:+.3f}），"
            f"起音弱（模型 {onset_text} / 音高激活 {pitch_onset_text}），"
            f"CQT 基频相对能量 {energy_text}，起始能量变化 {rise_text}，"
            f"时长 {feature.duration:.3f}s"
        )
    if _CODE_OVERTONE in codes:
        detail = feature.overtone_detail or {}
        parts.append(
            f"疑似泛音缺少基频支持：与下方音 {detail.get('lower_pitch')} "
            f"构成 {detail.get('harmonic_ratio')} 次谐波，"
            f"CQT 基频能量比 {detail.get('cqt_energy_ratio')}"
            f"（原保留阈值 {detail.get('existing_keep_threshold')}，"
            f"倍数 {detail.get('threshold_multiplier')}），无独立起音"
        )
    if _CODE_SHORT in codes:
        parts.append(
            f"极短且缺少明显起音：时长 {feature.duration:.3f}s，"
            f"起音强度 {onset_text} / 音高激活 {pitch_onset_text}，"
            f"CQT 基频相对能量 {energy_text}，起始能量变化 {rise_text}"
        )
    if _CODE_CONTINUITY in codes:
        detail = feature.continuity_detail or {}
        parts.append(
            f"同一声部连续性异常且缺少音频证据：前音 {detail.get('previous_pitch')} "
            f"/ 后音 {detail.get('next_pitch')}，跳跃 "
            f"{detail.get('leap_in_semitones')}/{detail.get('leap_out_semitones')} 半音，"
            f"起音 {onset_text} / 音高激活 {pitch_onset_text}，"
            f"CQT 基频相对能量 {energy_text}"
        )
    if not parts:
        parts.append("多证据组合判定为疑似误识别")
    return "；".join(parts)


def _entry(
    feature: NoteCleanupFeatures,
    codes: Sequence[str],
    reason: str,
    *,
    removed: bool,
) -> dict[str, Any]:
    note = feature.note
    return {
        "pitch": int(note.pitch),
        "start": round(float(note.start), 6),
        "end": round(float(note.end), 6),
        "duration": round(float(feature.duration), 6),
        "voice": int(note.voice),
        "confidence": round(float(note.confidence), 6),
        "onset_strength": round(float(note.onset_strength), 6),
        "codes": list(codes),
        "flags": [f"cleanup_{'removed' if removed else 'kept'}", *codes],
        "removed": bool(removed),
        "reason": reason,
        "evidence": {
            "confidence_threshold_margin": round(float(feature.confidence_margin), 6),
            "frame_only": bool(feature.frame_only),
            "possible_overtone_kept": bool(feature.possible_overtone_kept),
            "isolated_same_pitch": bool(feature.isolated),
            "weak_attack": bool(feature.weak_attack),
            "weak_fundamental": bool(feature.weak_fundamental),
            "relative_cqt_fundamental_energy": _round_or_none(feature.relative_energy),
            "local_neighbor_contrast": _round_or_none(feature.local_contrast),
            "energy_rise_at_onset": _round_or_none(feature.energy_rise),
            "audio_onset_support": _round_or_none(feature.audio_onset_support),
            "pitch_onset_activation": _round_or_none(feature.pitch_onset_activation),
            "overtone": feature.overtone_detail,
            "continuity": feature.continuity_detail,
        },
    }


def cleanup_notes(
    notes: Sequence[NoteEvent],
    *,
    config: TranscriptionConfig | None = None,
    mode: CleanupMode | str | None = None,
    fundamental_energy: np.ndarray | None = None,
    energy_times: np.ndarray | None = None,
    onset_analysis: OnsetAnalysis | None = None,
    pitch_onset_activations: np.ndarray | None = None,
    pitch_times: np.ndarray | None = None,
) -> CleanupResult:
    """Return a cleaned copy of ``notes`` plus a detailed cleanup report.

    ``notes`` and the returned kept notes keep their exact timing, pitch,
    velocity and voice; only diagnostic ``suspect_*`` flags may be appended to
    suspected-but-kept notes.  With ``mode=off`` the input list is returned
    unchanged and no note is removed.
    """
    config = config or TranscriptionConfig()
    resolved_mode = mode if mode is not None else config.cleanup_mode
    if not isinstance(resolved_mode, CleanupMode):
        resolved_mode = CleanupMode(str(resolved_mode))
    note_list = list(notes)
    threshold = float(config.pitch_confidence_threshold)
    min_duration = float(config.min_note_duration_s)
    thresholds = {
        "confidence_threshold": threshold,
        "min_note_duration_s": min_duration,
        "light_confidence_margin_max": 0.06,
        "medium_confidence_margin_max": 0.12,
        "diagnostic_confidence_margin_max": 0.12,
        "weak_relative_cqt_energy_max": 0.25,
        "weak_energy_rise_max": 1.35,
        "short_light_duration_max_s": round(max(0.065, min(0.12, 1.6 * min_duration)), 6),
        "short_medium_duration_max_s": round(max(0.10, min(0.18, 3.0 * min_duration)), 6),
        "overtone_reference_threshold_scale": 1.05,
        "overtone_light_multiplier_max": 1.15,
        "overtone_medium_multiplier_max": 1.8,
    }
    if resolved_mode is CleanupMode.OFF:
        report = CleanupReport(
            mode=resolved_mode.value,
            applied=False,
            before_count=len(note_list),
            after_count=len(note_list),
            removed_count=0,
            suspect_marked_count=0,
            thresholds=thresholds,
        )
        return CleanupResult(notes=note_list, report=report)
    if not note_list:
        report = CleanupReport(
            mode=resolved_mode.value,
            applied=True,
            before_count=0,
            after_count=0,
            removed_count=0,
            suspect_marked_count=0,
            thresholds=thresholds,
        )
        return CleanupResult(notes=note_list, report=report)

    # Pre-compute lookup structures once.
    notes_by_pitch: dict[int, list[int]] = {}
    for index, note in enumerate(note_list):
        notes_by_pitch.setdefault(int(note.pitch), []).append(index)

    voice_groups: dict[int, list[int]] = {}
    for index, note in enumerate(note_list):
        voice_groups.setdefault(int(note.voice), []).append(index)
    voice_neighbors: dict[int, tuple[int | None, int | None]] = {}
    for indices in voice_groups.values():
        indices.sort(key=lambda i: (note_list[i].start, note_list[i].pitch, note_list[i].end))
        for position, index in enumerate(indices):
            previous_index = indices[position - 1] if position > 0 else None
            next_index = indices[position + 1] if position + 1 < len(indices) else None
            voice_neighbors[index] = (previous_index, next_index)

    onset_times_sorted: np.ndarray | None = None
    onset_strengths_sorted: np.ndarray | None = None
    # Safety gate: without both audio-evidence grids no note may be removed;
    # suspected notes are kept and labelled instead.
    audio_evidence_sufficient = _sufficient_audio_evidence(
        fundamental_energy,
        energy_times,
        pitch_onset_activations,
        pitch_times,
    )
    if onset_analysis is not None and len(onset_analysis.onset_times):
        onset_times = np.asarray(onset_analysis.onset_times, dtype=np.float64)
        onset_strengths = np.asarray(onset_analysis.strengths, dtype=np.float32)
        order = np.argsort(onset_times)
        onset_times_sorted = onset_times[order]
        onset_strengths_sorted = onset_strengths[order]

    features = [
        _feature_row(
            index,
            note,
            note_list,
            confidence_threshold=threshold,
            min_duration_s=min_duration,
            fundamental_energy=fundamental_energy,
            energy_times=energy_times,
            pitch_onset_activations=pitch_onset_activations,
            pitch_times=pitch_times,
            notes_by_pitch=notes_by_pitch,
            voice_neighbors=voice_neighbors,
            onset_times_sorted=onset_times_sorted,
            onset_strengths_sorted=onset_strengths_sorted,
        )
        for index, note in enumerate(note_list)
    ]

    kept_notes: list[NoteEvent] = []
    filtered_notes: list[dict[str, Any]] = []
    marked_notes: list[dict[str, Any]] = []
    removed_by_code: dict[str, int] = {}
    marked_by_code: dict[str, int] = {}

    for feature in features:
        note = feature.note
        candidate_removal_codes = _removal_codes(feature, resolved_mode)
        removal_codes = candidate_removal_codes if audio_evidence_sufficient else []
        if removal_codes:
            reason = _reason_text(removal_codes, feature, resolved_mode)
            filtered_notes.append(_entry(feature, removal_codes, reason, removed=True))
            for code in removal_codes:
                removed_by_code[code] = removed_by_code.get(code, 0) + 1
            continue
        # Kept note: add non-destructive diagnostic flags for suspects.
        diagnostic_codes = feature.flagged_codes
        if not audio_evidence_sufficient and candidate_removal_codes:
            # Insufficient audio evidence: never delete, but keep the suspect
            # classification visible in notes_cleaned.json / cleanup_report.
            diagnostic_codes = tuple(
                dict.fromkeys((*diagnostic_codes, *candidate_removal_codes))
            )
        if diagnostic_codes:
            reason = _reason_text(diagnostic_codes, feature, resolved_mode)
            marked_notes.append(_entry(feature, diagnostic_codes, reason, removed=False))
            for code in diagnostic_codes:
                marked_by_code[code] = marked_by_code.get(code, 0) + 1
            new_flags = tuple(
                dict.fromkeys((*note.flags, *diagnostic_codes))
            )
            kept_notes.append(note.copy_with(flags=new_flags))
        else:
            kept_notes.append(note)

    report = CleanupReport(
        mode=resolved_mode.value,
        applied=True,
        before_count=len(note_list),
        after_count=len(kept_notes),
        removed_count=len(filtered_notes),
        suspect_marked_count=len(marked_notes),
        filtered_notes=filtered_notes,
        marked_notes=marked_notes,
        removed_by_code=removed_by_code,
        marked_by_code=marked_by_code,
        thresholds=thresholds,
    )
    return CleanupResult(notes=kept_notes, report=report)
