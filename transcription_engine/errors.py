"""Typed errors for the transcription pipeline."""

from __future__ import annotations


class TranscriptionEngineError(RuntimeError):
    """Base class for errors that should be shown to a user."""


class ConfigError(TranscriptionEngineError, ValueError):
    """The user supplied an invalid configuration."""


class AudioLoadError(TranscriptionEngineError):
    """The input audio could not be decoded."""


class PreprocessingError(TranscriptionEngineError):
    """Audio preprocessing failed."""


class ModelError(TranscriptionEngineError):
    """Base error for model lookup, downloads and verification."""


class ModelNotFoundError(ModelError):
    """A requested model id is not registered."""


class ModelDownloadError(ModelError):
    """A model download failed or exceeded its deadline."""


class ModelIntegrityError(ModelError):
    """A downloaded model failed its size or SHA256 check."""


class PitchDetectionError(TranscriptionEngineError):
    """Polyphonic pitch analysis failed."""


class OnsetDetectionError(TranscriptionEngineError):
    """Audio onset analysis failed."""


class BeatTrackingError(TranscriptionEngineError):
    """Beat/tempo analysis failed."""


class NoteDetectionError(TranscriptionEngineError):
    """Decoding piano-roll activations into notes failed."""


class FusionError(TranscriptionEngineError):
    """Fusing note events failed."""


class VoiceAssignmentError(TranscriptionEngineError):
    """Voice assignment failed."""


class QuantizationError(TranscriptionEngineError):
    """Optional rhythmic quantisation failed."""


class MidiExportError(TranscriptionEngineError):
    """MIDI export failed."""


class MidiValidationError(TranscriptionEngineError):
    """A generated MIDI file failed validation."""


class StageExecutionError(TranscriptionEngineError):
    """Wrap a failure with the pipeline stage that raised it."""

    def __init__(self, stage: str, cause: BaseException):
        super().__init__(f"阶段 {stage!r} 失败: {type(cause).__name__}: {cause}")
        self.stage = stage
        self.cause = cause
