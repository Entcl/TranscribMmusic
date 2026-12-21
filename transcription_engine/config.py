"""User-facing transcription configuration."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

from .errors import ConfigError


class RecognitionMode(str, Enum):
    FAST = "fast"
    HIGH_ACCURACY = "high_accuracy"


class BeatMode(str, Enum):
    AUTO = "auto"
    MANUAL = "manual"


class QuantizationMode(str, Enum):
    OFF = "off"
    LIGHT = "light"
    MEDIUM = "medium"
    STRONG = "strong"


class RhythmGrid(str, Enum):
    AUTO = "auto"
    QUARTER = "quarter"
    EIGHTH = "eighth"
    SIXTEENTH = "sixteenth"
    TRIPLET = "triplet"


class CleanupMode(str, Enum):
    """Conservative post-processing strength for likely spurious notes."""

    OFF = "off"
    LIGHT = "light"
    MEDIUM = "medium"


GRID_SUBDIVISIONS: dict[RhythmGrid, int | None] = {
    RhythmGrid.AUTO: None,
    RhythmGrid.QUARTER: 1,
    RhythmGrid.EIGHTH: 2,
    RhythmGrid.SIXTEENTH: 4,
    RhythmGrid.TRIPLET: 3,
}

QUANTIZATION_STRENGTH: dict[QuantizationMode, float] = {
    QuantizationMode.OFF: 0.0,
    QuantizationMode.LIGHT: 0.35,
    QuantizationMode.MEDIUM: 0.65,
    QuantizationMode.STRONG: 1.0,
}


@dataclass(frozen=True)
class TranscriptionConfig:
    """Configuration for one transcription run.

    All times are in seconds.  The active pitch threshold is intentionally the
    only confidence knob exposed by the UI; the neural onset threshold is
    derived from it and recorded in diagnostics.
    """

    mode: RecognitionMode = RecognitionMode.HIGH_ACCURACY
    polyphonic: bool = True
    source_separation: bool = False
    beat_mode: BeatMode = BeatMode.AUTO
    manual_bpm: float | None = None
    quantization: QuantizationMode = QuantizationMode.OFF
    rhythm_grid: RhythmGrid = RhythmGrid.AUTO
    cleanup_mode: CleanupMode = CleanupMode.LIGHT
    pitch_confidence_threshold: float = 0.5
    min_note_duration_s: float = 0.05
    voice_count: int | None = None
    device: str = "auto"
    model_dir: str | None = None
    download_timeout_s: float = 900.0
    onset_snap_tolerance_s: float = 0.035
    batch_size: int = 4
    allow_frame_only_notes: bool = True
    max_audio_seconds: float | None = None
    ensure_model: bool = True

    def __post_init__(self) -> None:
        one_d = {
            "mode": RecognitionMode,
            "beat_mode": BeatMode,
            "quantization": QuantizationMode,
            "rhythm_grid": RhythmGrid,
            "cleanup_mode": CleanupMode,
        }
        for name, enum in one_d.items():
            value = getattr(self, name)
            if not isinstance(value, enum):
                try:
                    object.__setattr__(self, name, enum(value))
                except ValueError as exc:
                    allowed = ", ".join(item.value for item in enum)
                    raise ConfigError(f"{name} must be one of: {allowed}") from exc
        if not 0.01 <= float(self.pitch_confidence_threshold) <= 1.0:
            raise ConfigError("pitch_confidence_threshold must be in [0.01, 1.0]")
        if not 0.01 <= float(self.min_note_duration_s) <= 5.0:
            raise ConfigError("min_note_duration_s must be in [0.01, 5.0]")
        if self.beat_mode is BeatMode.MANUAL:
            if self.manual_bpm is None:
                raise ConfigError("manual_bpm is required when beat_mode is manual")
            if not 20.0 <= float(self.manual_bpm) <= 400.0:
                raise ConfigError("manual_bpm must be in [20, 400]")
        elif self.manual_bpm is not None and not 20.0 <= float(self.manual_bpm) <= 400.0:
            raise ConfigError("manual_bpm must be in [20, 400]")
        if self.voice_count is not None and not 1 <= int(self.voice_count) <= 16:
            raise ConfigError("voice_count must be in [1, 16] or None")
        if str(self.device).lower() not in {"auto", "cpu", "cuda"}:
            raise ConfigError("device must be auto, cpu or cuda")
        if float(self.download_timeout_s) <= 0:
            raise ConfigError("download_timeout_s must be positive")
        if float(self.onset_snap_tolerance_s) < 0 or float(self.onset_snap_tolerance_s) > 0.2:
            raise ConfigError("onset_snap_tolerance_s must be in [0, 0.2]")
        if int(self.batch_size) < 1 or int(self.batch_size) > 32:
            raise ConfigError("batch_size must be in [1, 32]")
        if self.max_audio_seconds is not None and float(self.max_audio_seconds) <= 0:
            raise ConfigError("max_audio_seconds must be positive or None")

    @property
    def onset_threshold(self) -> float:
        """Derive an onset threshold close to Basic Pitch's launch defaults."""
        return float(min(0.9, max(0.3, self.pitch_confidence_threshold)))

    @property
    def frame_threshold(self) -> float:
        return float(self.pitch_confidence_threshold)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key, value in list(payload.items()):
            if isinstance(value, Enum):
                payload[key] = value.value
        return payload

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "TranscriptionConfig":
        known = {item.name for item in fields(cls)}
        filtered = {key: value for key, value in values.items() if key in known}
        return cls(**filtered)

    @classmethod
    def preset(cls, name: str) -> "TranscriptionConfig":
        name = name.lower()
        if name in {"fast", "快速", "dsp"}:
            return cls(mode=RecognitionMode.FAST)
        if name in {"high", "high_accuracy", "高精度", "accurate"}:
            return cls(mode=RecognitionMode.HIGH_ACCURACY)
        raise ConfigError(f"unknown preset: {name!r}")

    def model_directory(self, default_root: str | Path | None = None) -> Path:
        if self.model_dir:
            return Path(self.model_dir).expanduser().resolve()
        env_dir = os.environ.get("TRANSCRIPTION_MODEL_DIR", "").strip()
        if env_dir:
            return Path(env_dir).expanduser().resolve()
        if default_root is not None:
            return Path(default_root).expanduser().resolve()
        return (Path(__file__).resolve().parent.parent / "models").resolve()
