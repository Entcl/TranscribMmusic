"""Independent multi-voice automatic music transcription engine.

The package intentionally does not import the legacy MuScriptor call path.  The
old engine remains available from the Streamlit UI and the new engine can be
used standalone through :func:`run_pipeline` or ``python -m transcription_engine``.
"""

from .config import (
    BeatMode,
    CleanupMode,
    QuantizationMode,
    RecognitionMode,
    RhythmGrid,
    TranscriptionConfig,
)
from .models import NoteEvent, StageProgress, TranscriptionResult

__all__ = [
    "BeatMode",
    "CleanupMode",
    "NoteEvent",
    "QuantizationMode",
    "RecognitionMode",
    "RhythmGrid",
    "StageProgress",
    "TranscriptionConfig",
    "TranscriptionResult",
    "run_pipeline",
]

__version__ = "2.0.0-alpha.1"


def run_pipeline(*args, **kwargs) -> TranscriptionResult:
    """Lazy wrapper so importing the small data model stays cheap."""
    from .pipeline import run_pipeline as _run_pipeline

    return _run_pipeline(*args, **kwargs)
