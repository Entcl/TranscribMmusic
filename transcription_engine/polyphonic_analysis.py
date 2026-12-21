"""Harmonic multi-pitch analysis and overtone diagnostics.

The fast path uses a fixed harmonic dictionary and KL-divergence NMF over a
constant-Q spectrum.  It is genuinely polyphonic: every frame has 88 nonnegative
pitch activations and the NMF is never restricted to one winning pitch.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .errors import PitchDetectionError
from .models import MIDI_HIGH, MIDI_LOW, MIDI_PITCH_COUNT, NoteEvent

DEFAULT_BINS_PER_SEMITONE = 3
OVERTONE_RATIOS = (2, 3, 4, 5, 6)


def midi_to_hz(pitch: float | np.ndarray) -> float | np.ndarray:
    return 440.0 * 2.0 ** ((np.asarray(pitch, dtype=np.float64) - 69.0) / 12.0)


def build_harmonic_dictionary(
    *,
    bins_per_semitone: int = DEFAULT_BINS_PER_SEMITONE,
    pitch_count: int = MIDI_PITCH_COUNT,
    harmonics: int = 6,
    harmonic_decay: float = 0.95,
    spread_bins: float = 0.62,
) -> np.ndarray:
    """Construct a fixed harmonic template matrix ``[freq_bins, pitches]``."""
    n_bins = pitch_count * bins_per_semitone
    matrix = np.zeros((n_bins, pitch_count), dtype=np.float32)
    for column in range(pitch_count):
        midi = MIDI_LOW + column
        for harmonic in range(1, harmonics + 1):
            target_midi = midi + 12.0 * math.log2(harmonic)
            center = (target_midi - MIDI_LOW) * bins_per_semitone
            if center < -3 or center > n_bins + 3:
                continue
            low = max(0, int(math.floor(center - 4 * spread_bins)))
            high = min(n_bins, int(math.ceil(center + 4 * spread_bins)) + 1)
            positions = np.arange(low, high, dtype=np.float64)
            amplitude = harmonic ** (-harmonic_decay)
            weights = np.exp(-0.5 * ((positions - center) / spread_bins) ** 2)
            matrix[low:high, column] += (amplitude * weights).astype(np.float32)
        total = float(matrix[:, column].sum())
        if total > 0:
            matrix[:, column] /= total
    return matrix


def compute_cqt(
    samples: np.ndarray,
    sample_rate: int,
    *,
    hop_length: int = 512,
    bins_per_semitone: int = DEFAULT_BINS_PER_SEMITONE,
    filter_scale: float = 0.7,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a magnitude CQT covering MIDI 21-108 and its frame times."""
    import librosa

    signal = np.asarray(samples, dtype=np.float32)
    if signal.ndim != 1 or len(signal) < 2048:
        raise PitchDetectionError("CQT 需要至少 2048 个单声道采样")
    bins_per_octave = 12 * int(bins_per_semitone)
    cqt = librosa.cqt(
        signal,
        sr=int(sample_rate),
        hop_length=int(hop_length),
        fmin=float(librosa.midi_to_hz(MIDI_LOW)),
        n_bins=MIDI_PITCH_COUNT * int(bins_per_semitone),
        bins_per_octave=bins_per_octave,
        filter_scale=float(filter_scale),
    )
    times = librosa.frames_to_time(
        np.arange(cqt.shape[1]), sr=int(sample_rate), hop_length=int(hop_length)
    ).astype(np.float64)
    return np.abs(cqt).astype(np.float32), times


def fundamental_energy_from_cqt(
    cqt_magnitude: np.ndarray,
    *,
    bins_per_semitone: int = DEFAULT_BINS_PER_SEMITONE,
) -> np.ndarray:
    """Take the local maximum around each equal-tempered fundamental bin."""
    if cqt_magnitude.ndim != 2:
        raise PitchDetectionError("CQT magnitude must be 2-D")
    energy = np.zeros((cqt_magnitude.shape[1], MIDI_PITCH_COUNT), dtype=np.float32)
    for column in range(MIDI_PITCH_COUNT):
        center = column * bins_per_semitone
        low = max(0, center - 1)
        high = min(cqt_magnitude.shape[0], center + 2)
        energy[:, column] = np.max(cqt_magnitude[low:high], axis=0)
    return energy


def compute_cqt_pitch_energy(
    samples: np.ndarray,
    sample_rate: int,
    times: np.ndarray | None = None,
    *,
    hop_length: int = 256,
    bins_per_semitone: int = DEFAULT_BINS_PER_SEMITONE,
    filter_scale: float = 0.7,
) -> np.ndarray:
    """Spectral energy near each fundamental, interpolated to ``times``."""
    magnitude, cqt_times = compute_cqt(
        samples,
        sample_rate,
        hop_length=hop_length,
        bins_per_semitone=bins_per_semitone,
        filter_scale=filter_scale,
    )
    energy = fundamental_energy_from_cqt(
        magnitude, bins_per_semitone=bins_per_semitone
    )
    if times is None:
        return energy
    requested = np.asarray(times, dtype=np.float64)
    output = np.empty((len(requested), MIDI_PITCH_COUNT), dtype=np.float32)
    for column in range(MIDI_PITCH_COUNT):
        output[:, column] = np.interp(
            requested, cqt_times, energy[:, column], left=0.0, right=0.0
        )
    return output


def fixed_dictionary_nmf(
    cqt_magnitude: np.ndarray,
    dictionary: np.ndarray,
    *,
    iterations: int = 35,
    block_frames: int = 256,
    sparsity: float = 0.02,
    progress: Any | None = None,
) -> np.ndarray:
    """Fit ``magnitude ~= dictionary @ activation`` with KL-NMF and L1 penalty."""
    x = np.asarray(cqt_magnitude, dtype=np.float32)
    w = np.asarray(dictionary, dtype=np.float32)
    if x.ndim != 2 or w.ndim != 2 or x.shape[0] != w.shape[0]:
        raise PitchDetectionError(
            f"NMF 维度不匹配: spectrum={x.shape}, dictionary={w.shape}"
        )
    n_pitches = w.shape[1]
    if x.shape[1] == 0:
        return np.zeros((n_pitches, 0), dtype=np.float32)
    reference = float(np.percentile(x, 99.5))
    if reference <= 1e-9:
        return np.zeros((n_pitches, x.shape[1]), dtype=np.float32)
    x_scaled = x / reference
    denominator = w.sum(axis=0, keepdims=True).T + float(sparsity) + 1e-7
    activation = np.zeros((n_pitches, x.shape[1]), dtype=np.float32)
    eps = 1e-7
    n_blocks = int(math.ceil(x.shape[1] / max(1, block_frames)))
    for block in range(n_blocks):
        left = block * block_frames
        right = min(x.shape[1], left + block_frames)
        xb = x_scaled[:, left:right]
        h = np.maximum(w.T @ xb, eps).astype(np.float32)
        for _ in range(max(1, iterations)):
            reconstructed = w @ h + eps
            ratio = xb / reconstructed
            h *= (w.T @ ratio) / denominator
        activation[:, left:right] = h
        if progress is not None:
            progress((block + 1) / n_blocks)
    scale = float(np.percentile(activation, 99.5))
    if scale <= 1e-9:
        return np.zeros_like(activation)
    return np.clip((activation - 0.015 * scale) / (0.985 * scale), 0.0, 1.0)


def derive_onset_activations(
    note_activations: np.ndarray, *, lag_frames: int = 2
) -> np.ndarray:
    """Derive per-pitch onset evidence from positive activation changes."""
    note = np.asarray(note_activations, dtype=np.float32)
    if note.ndim != 2:
        raise PitchDetectionError("note activations must be 2-D")
    lag = max(1, int(lag_frames))
    previous = np.zeros_like(note)
    previous[lag:] = note[:-lag]
    delta = np.maximum(note - previous, 0.0).astype(np.float32)
    if not delta.size:
        return delta
    scale = max(float(np.percentile(delta, 99.5)), 0.2)
    return np.clip(delta / scale, 0.0, 1.0)


def analyze_cqt_harmonic(
    samples: np.ndarray,
    sample_rate: int,
    *,
    hop_length: int = 512,
    iterations: int = 35,
    block_frames: int = 256,
    harmonics: int = 6,
    sparsity: float = 0.02,
    filter_scale: float = 0.7,
    progress: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run CQT -> fixed harmonic dictionary KL-NMF.

    Returns ``(times, note_activations, onset_activations, fundamental_energy)``.
    """
    magnitude, times = compute_cqt(
        samples,
        sample_rate,
        hop_length=hop_length,
        filter_scale=filter_scale,
    )
    dictionary = build_harmonic_dictionary(harmonics=harmonics)
    activation = fixed_dictionary_nmf(
        magnitude,
        dictionary,
        iterations=iterations,
        block_frames=block_frames,
        sparsity=sparsity,
        progress=progress,
    ).T
    onsets = derive_onset_activations(activation)
    fundamental = fundamental_energy_from_cqt(magnitude)
    return times, activation, onsets, fundamental


@dataclass
class OvertoneSuspicion:
    candidate_index: int
    candidate_pitch: int
    lower_index: int
    lower_pitch: int
    harmonic_ratio: int
    energy_ratio: float | None
    threshold: float | None
    energy_rise_ratio: float | None
    independent_attack: bool
    removed: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mean_energy(
    energy: np.ndarray,
    times: np.ndarray,
    column: int,
    start: float,
    end: float,
) -> float:
    mask = (times >= start) & (times < end)
    if not np.any(mask):
        nearest = int(np.argmin(np.abs(times - start)))
        return float(energy[nearest, column])
    return float(np.mean(energy[mask, column]))


def find_overtone_suspects(
    notes: list[NoteEvent],
    fundamental_energy: np.ndarray | None,
    energy_times: np.ndarray | None,
    *,
    start_tolerance_s: float = 0.04,
    threshold_scale: float = 1.05,
) -> list[OvertoneSuspicion]:
    """Identify higher notes that are plausible harmonics of a simultaneous note.

    The decision uses both timing and spectral energy.  A real octave doubling
    usually has an energy ratio larger than the expected single-note harmonic
    decay and is kept; ambiguous cases remain in the output as regular notes.
    """
    suggestions: list[OvertoneSuspicion] = []
    energy_ok = (
        fundamental_energy is not None
        and energy_times is not None
        and len(fundamental_energy) == len(energy_times)
    )
    for candidate_index, candidate in enumerate(notes):
        best: tuple[int, int, float, float] | None = None
        for lower_index, lower in enumerate(notes):
            if lower_index == candidate_index:
                continue
            if "short_local_evidence" in lower.flags:
                # A tentative short-note recovery must not be used as the
                # sole harmonic explanation for deleting a stronger note.
                # It may still be filtered itself as an overtone candidate.
                continue
            semitones = candidate.pitch - lower.pitch
            if semitones <= 0:
                continue
            ratio_float = 2.0 ** (semitones / 12.0)
            ratio = int(round(ratio_float))
            # Equal temperament's 3rd/5th/6th harmonic sits a few cents away
            # from a whole-semitone interval (e.g. 19.02, 27.86, 31.02
            # semitones).  A 1e-3 ratio tolerance rejected every non-octave
            # harmonic and left ghosts a twelfth/fifth above sustained notes.
            if (
                ratio not in OVERTONE_RATIOS
                or abs(ratio_float - ratio) / float(ratio) > 0.03
            ):
                continue
            # The harmonic source may have started earlier and still be sounding:
            # Basic Pitch frequently emits a delayed ghost an octave/twelfth
            # above a sustained bass note even when there is no new attack.
            if lower.start > candidate.start + start_tolerance_s:
                continue
            if lower.end <= candidate.start + 0.015:
                continue
            # Favour the nearest lower active note with a harmonic interval.
            score = float(semitones) + 20.0 * max(0.0, candidate.start - lower.start)
            if best is None or score < best[2]:
                best = (lower_index, ratio, score, float(semitones))
        if best is None:
            continue
        lower_index, ratio, _, _ = best
        lower = notes[lower_index]
        energy_ratio: float | None = None
        threshold: float | None = None
        energy_rise_ratio: float | None = None
        independent_attack = False
        candidate_col = candidate.pitch - MIDI_LOW
        if energy_ok:
            window_end = min(candidate.end, candidate.start + 0.14)
            lower_col = lower.pitch - MIDI_LOW
            if 0 <= candidate_col < MIDI_PITCH_COUNT and 0 <= lower_col < MIDI_PITCH_COUNT:
                candidate_energy = _mean_energy(
                    fundamental_energy, energy_times, candidate_col, candidate.start, window_end
                )
                lower_energy = _mean_energy(
                    fundamental_energy, energy_times, lower_col, candidate.start, window_end
                )
                if lower_energy > 1e-9:
                    energy_ratio = candidate_energy / lower_energy
                    threshold = threshold_scale / float(ratio)
            starts_together = abs(candidate.start - lower.start) <= start_tolerance_s
            if not starts_together and 0 <= candidate_col < MIDI_PITCH_COUNT:
                before_mask = (energy_times >= candidate.start - 0.075) & (
                    energy_times < candidate.start
                )
                after_mask = (energy_times >= candidate.start) & (
                    energy_times < min(candidate.end, candidate.start + 0.075)
                )
                if np.any(before_mask) and np.any(after_mask):
                    before = float(np.mean(fundamental_energy[before_mask, candidate_col]))
                    after = float(np.mean(fundamental_energy[after_mask, candidate_col]))
                    if before > 1e-9:
                        energy_rise_ratio = after / before
                        # A genuine mid-sustain re-attack (including a quiet
                        # octave note) raises the fundamental band.  A ghost
                        # overtone of an already sounding low note does not
                        # (observed ghost ratios were ~0.95, true re-attacks
                        # ~1.24-1.28 in the labelled suite).
                        independent_attack = energy_rise_ratio > 1.20
        removed = bool(
            energy_ratio is not None
            and threshold is not None
            and energy_ratio < threshold
            and not independent_attack
        )
        if energy_ratio is None:
            reason = "存在同时谐波关系，但缺少频谱证据，未删除"
        elif removed:
            reason = (
                f"候选 {candidate.pitch} 与 {lower.pitch} 构成 {ratio} 次谐波，"
                f"能量比 {energy_ratio:.3f} < {threshold:.3f}"
            )
        else:
            if independent_attack:
                reason = (
                    f"能量比 {energy_ratio:.3f} 低于阈值 {threshold:.3f}，"
                    f"但起始处基频能量上升 {energy_rise_ratio:.2f}×，"
                    "识别为独立起音并保留"
                )
            else:
                reason = (
                    f"能量比 {energy_ratio:.3f} 达到保留阈值 {threshold:.3f}，"
                    "按可能的真实八度/和音保留"
                )
        suggestions.append(
            OvertoneSuspicion(
                candidate_index=candidate_index,
                candidate_pitch=candidate.pitch,
                lower_index=lower_index,
                lower_pitch=lower.pitch,
                harmonic_ratio=ratio,
                energy_ratio=energy_ratio,
                threshold=threshold,
                energy_rise_ratio=energy_rise_ratio,
                independent_attack=independent_attack,
                removed=removed,
                reason=reason,
            )
        )
    return suggestions


def filter_overtone_notes(
    notes: list[NoteEvent],
    fundamental_energy: np.ndarray | None,
    energy_times: np.ndarray | None,
    *,
    start_tolerance_s: float = 0.04,
) -> tuple[list[NoteEvent], list[OvertoneSuspicion]]:
    """Remove only spectrally confirmed overtone candidates."""
    suspicions = find_overtone_suspects(
        notes, fundamental_energy, energy_times, start_tolerance_s=start_tolerance_s
    )
    removed_indices = {item.candidate_index for item in suspicions if item.removed}
    kept: list[NoteEvent] = []
    for index, note in enumerate(notes):
        if index in removed_indices:
            continue
        retained_flags = note.flags
        suspicious = [
            item for item in suspicions if item.candidate_index == index and not item.removed
        ]
        role = "possible_overtone_kept" if suspicious else note.harmonic_role
        if suspicious and "possible_overtone_kept" not in retained_flags:
            retained_flags = (*retained_flags, "possible_overtone_kept")
        kept.append(note.copy_with(harmonic_role=role, flags=retained_flags))
    return kept, suspicions
