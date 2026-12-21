"""Shared, serialisable data model for the transcription engine."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

import numpy as np

MIDI_LOW = 21
MIDI_HIGH = 108
MIDI_PITCH_COUNT = MIDI_HIGH - MIDI_LOW + 1


def _finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


@dataclass(slots=True)
class NoteEvent:
    """One detected note.

    ``start`` and ``end`` are always raw, unquantised seconds.  Quantisation is
    represented by separate :class:`NoteEvent` copies returned alongside the raw
    notes; the raw event is never edited in place.
    """

    pitch: int
    start: float
    end: float
    velocity: int = 80
    voice: int = 0
    confidence: float = 0.5
    source: str = "unknown"
    onset_strength: float = 0.0
    harmonic_role: str = "fundamental"
    voice_confidence: float = 1.0
    flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.pitch, bool) or not isinstance(self.pitch, (int, np.integer)):
            raise ValueError(f"pitch must be an integer MIDI note, got {self.pitch!r}")
        self.pitch = int(self.pitch)
        if not 0 <= self.pitch <= 127:
            raise ValueError(f"pitch out of MIDI range: {self.pitch}")
        self.start = _finite(self.start, "start")
        self.end = _finite(self.end, "end")
        if self.end <= self.start:
            raise ValueError(f"note end ({self.end}) must be greater than start ({self.start})")
        if not isinstance(self.velocity, (int, np.integer)):
            raise ValueError("velocity must be an integer")
        self.velocity = int(np.clip(int(self.velocity), 1, 127))
        self.voice = int(self.voice)
        if self.voice < 0:
            raise ValueError("voice must be non-negative")
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))
        self.onset_strength = float(np.clip(self.onset_strength, 0.0, 1.0))
        self.voice_confidence = float(np.clip(self.voice_confidence, 0.0, 1.0))
        if isinstance(self.flags, list):
            self.flags = tuple(str(item) for item in self.flags)
        elif not isinstance(self.flags, tuple):
            self.flags = tuple(self.flags)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = {
            "pitch": self.pitch,
            "start": round(self.start, 6),
            "end": round(self.end, 6),
            "velocity": self.velocity,
            "voice": self.voice,
            "confidence": round(self.confidence, 6),
        }
        optional = {
            "source": self.source,
            "onset_strength": round(self.onset_strength, 6),
            "harmonic_role": self.harmonic_role,
            "voice_confidence": round(self.voice_confidence, 6),
            "flags": list(self.flags),
        }
        payload.update(optional)
        if extra:
            payload.update(extra)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NoteEvent":
        known = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})

    def copy_with(self, **changes: Any) -> "NoteEvent":
        return replace(self, **changes)


@dataclass
class PitchAnalysis:
    """Frame-level polyphonic pitch evidence and decoded notes."""

    backend: str
    times: np.ndarray
    note_activations: np.ndarray
    onset_activations: np.ndarray
    notes: list[NoteEvent] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    fundamental_energy: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.times = np.asarray(self.times, dtype=np.float64)
        self.note_activations = np.asarray(self.note_activations, dtype=np.float32)
        self.onset_activations = np.asarray(self.onset_activations, dtype=np.float32)
        if self.note_activations.ndim != 2:
            raise ValueError("note_activations must be a 2-D [frames, 88] matrix")
        expected = (len(self.times), MIDI_PITCH_COUNT)
        if self.note_activations.shape != expected:
            raise ValueError(
                f"note_activations shape {self.note_activations.shape} != {expected}"
            )
        if self.onset_activations.shape != expected:
            raise ValueError(
                f"onset_activations shape {self.onset_activations.shape} != {expected}"
            )
        if self.fundamental_energy is not None:
            self.fundamental_energy = np.asarray(self.fundamental_energy, dtype=np.float32)
            if self.fundamental_energy.shape != expected:
                raise ValueError(
                    "fundamental_energy shape "
                    f"{self.fundamental_energy.shape} != {expected}"
                )

    def summary(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "frames": int(len(self.times)),
            "frame_rate_hz": (
                float(1.0 / np.median(np.diff(self.times)))
                if len(self.times) > 1
                else None
            ),
            "decoded_notes": len(self.notes),
            "note_activation_peak": float(np.max(self.note_activations))
            if self.note_activations.size
            else 0.0,
            "onset_activation_peak": float(np.max(self.onset_activations))
            if self.onset_activations.size
            else 0.0,
            **self.metadata,
        }


@dataclass
class OnsetAnalysis:
    """Audio-derived onset envelope (independent of pitch/beat tracking)."""

    times: np.ndarray
    envelope: np.ndarray
    onset_times: np.ndarray
    strengths: np.ndarray
    frame_duration_s: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.times = np.asarray(self.times, dtype=np.float64)
        self.envelope = np.asarray(self.envelope, dtype=np.float32)
        self.onset_times = np.asarray(self.onset_times, dtype=np.float64)
        self.strengths = np.asarray(self.strengths, dtype=np.float32)
        if len(self.envelope) != len(self.times):
            raise ValueError("onset envelope and time axis length differ")
        if len(self.onset_times) != len(self.strengths):
            raise ValueError("onset times and strengths length differ")

    def summary(self) -> dict[str, Any]:
        return {
            "frames": int(len(self.times)),
            "frame_duration_s": float(self.frame_duration_s),
            "onsets": int(len(self.onset_times)),
            **self.metadata,
        }


@dataclass
class BeatGrid:
    """A beat track and the tempo map derived from it."""

    bpm: float
    beat_times: np.ndarray
    downbeats: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    beats_per_bar: int | None = None
    tempo_map: list[tuple[float, float]] = field(default_factory=list)
    steady: bool = True
    confidence: float = 0.5
    source: str = "unknown"
    downbeat_confidence: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.bpm = float(self.bpm)
        if not math.isfinite(self.bpm) or self.bpm <= 0:
            raise ValueError(f"invalid BPM: {self.bpm!r}")
        self.beat_times = np.asarray(self.beat_times, dtype=np.float64)
        self.downbeats = np.asarray(self.downbeats, dtype=np.float64)
        if len(self.beat_times) > 1 and np.any(np.diff(self.beat_times) <= 0):
            raise ValueError("beat_times must be strictly increasing")
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))

    @property
    def median_period(self) -> float:
        if len(self.beat_times) > 1:
            return float(np.median(np.diff(self.beat_times)))
        return 60.0 / self.bpm

    def to_dict(self) -> dict[str, Any]:
        return {
            "bpm": round(self.bpm, 4),
            "beat_times": [round(float(x), 6) for x in self.beat_times],
            "downbeats": [round(float(x), 6) for x in self.downbeats],
            "beats_per_bar": self.beats_per_bar,
            "tempo_map": [[round(float(t), 6), round(float(b), 4)] for t, b in self.tempo_map],
            "steady": bool(self.steady),
            "confidence": round(self.confidence, 5),
            "source": self.source,
            "downbeat_confidence": round(self.downbeat_confidence, 5),
            "metadata": self.metadata,
        }


@dataclass
class QuantizationReport:
    requested_mode: str
    requested_grid: str
    resolved_grid: str | None
    subdivisions_per_beat: int | None
    strength: float
    applied: bool
    mean_abs_start_shift_ms: float = 0.0
    max_abs_start_shift_ms: float = 0.0
    notes: int = 0
    reason: str = ""
    grid_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QuantizedNotes:
    notes: list[NoteEvent]
    report: QuantizationReport


@dataclass
class MidiExportResult:
    path: str
    quantized: bool
    note_count: int
    voice_count: int
    track_count: int
    duration_s: float
    ticks_per_beat: int
    tempo_events: list[dict[str, Any]]
    channel_by_voice: dict[int, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MidiValidationReport:
    path: str
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    note_count: int = 0
    track_count: int = 0
    duration_s: float = 0.0
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class StageProgress:
    stage: str
    label: str
    fraction: float
    message: str
    elapsed_s: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["fraction"] = round(float(self.fraction), 5)
        payload["elapsed_s"] = round(float(self.elapsed_s), 3)
        return payload


@dataclass
class StageReport:
    stage: str
    label: str
    duration_s: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TranscriptionResult:
    input_path: str
    output_dir: str
    config: dict[str, Any]
    notes: list[NoteEvent]
    quantized_notes: list[NoteEvent] | None
    beat_grid: BeatGrid | None
    onset_analysis: OnsetAnalysis | None
    pitch_backend: str
    files: dict[str, str]
    validation: list[MidiValidationReport]
    quantization: QuantizationReport | None
    stages: list[StageReport]
    diagnostics: dict[str, Any]
    cleaned_notes: list[NoteEvent] | None = None
    cleanup: Any | None = None
    # Non-serialised in-memory evidence (analysis grids + onset analysis) used
    # for non-destructive cleanup A/B comparison of the same transcription.
    # It is intentionally excluded from ``to_dict`` / result.json.
    cleanup_evidence: dict[str, Any] | None = None

    @property
    def raw_midi(self) -> str | None:
        return self.files.get("raw_midi")

    @property
    def cleaned_midi(self) -> str | None:
        return self.files.get("cleaned_midi")

    @property
    def quantized_midi(self) -> str | None:
        return self.files.get("quantized_midi")

    def to_dict(self, include_notes: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "input_path": self.input_path,
            "output_dir": self.output_dir,
            "config": self.config,
            "pitch_backend": self.pitch_backend,
            "files": self.files,
            "beat_grid": self.beat_grid.to_dict() if self.beat_grid else None,
            "onset_analysis": self.onset_analysis.summary() if self.onset_analysis else None,
            "quantization": self.quantization.to_dict() if self.quantization else None,
            "cleanup": self.cleanup.to_dict() if self.cleanup is not None else None,
            "validation": [item.to_dict() for item in self.validation],
            "stages": [item.to_dict() for item in self.stages],
            "diagnostics": self.diagnostics,
            "note_count": len(self.notes),
            "cleaned_note_count": (
                len(self.cleaned_notes) if self.cleaned_notes is not None else len(self.notes)
            ),
        }
        if include_notes:
            payload["notes"] = [note.to_dict() for note in self.notes]
            payload["cleaned_notes"] = (
                [note.to_dict() for note in self.cleaned_notes]
                if self.cleaned_notes is not None
                else None
            )
            payload["quantized_notes"] = (
                [note.to_dict() for note in self.quantized_notes]
                if self.quantized_notes is not None
                else None
            )
        return payload
