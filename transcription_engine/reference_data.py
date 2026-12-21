"""Load labelled GuitarSet fixtures without adding an annotation dependency."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .models import NoteEvent

GUITARSET_LICENSE = "CC BY 4.0"
GUITARSET_RECORD = "https://zenodo.org/records/3371780"
GUITARSET_ATTRIBUTION = (
    "GuitarSet (Xi et al., ISMIR 2018), Zenodo record 3371780, CC BY 4.0. "
    "Fixture files are unmodified members of audio_mono-mic.zip and annotation.zip."
)


@dataclass
class RealFixture:
    name: str
    title: str
    audio_path: str
    jams_path: str
    notes: list[NoteEvent]
    beat_times: np.ndarray
    duration_s: float
    license: str = GUITARSET_LICENSE
    attribution: str = GUITARSET_ATTRIBUTION
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "audio_path": self.audio_path,
            "jams_path": self.jams_path,
            "note_count": len(self.notes),
            "beat_count": len(self.beat_times),
            "duration_s": self.duration_s,
            "license": self.license,
            "attribution": self.attribution,
            "metadata": self.metadata,
        }


def load_guitarset_jams(
    jams_path: str | Path,
    *,
    source: str = "guitarset",
) -> tuple[list[NoteEvent], np.ndarray, dict[str, Any]]:
    """Extract per-string MIDI note annotations and beat positions from JAMS."""
    path = Path(jams_path).expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    notes: list[NoteEvent] = []
    beats: list[float] = []
    tempo_values: list[float] = []
    for annotation in data.get("annotations", []):
        namespace = annotation.get("namespace")
        annotation_metadata = annotation.get("annotation_metadata") or {}
        if namespace == "note_midi":
            try:
                string_index = int(annotation_metadata.get("data_source", 0))
            except (TypeError, ValueError):
                string_index = 0
            for item in annotation.get("data") or []:
                start = float(item.get("time", 0.0))
                duration = float(item.get("duration", 0.0))
                value = float(item.get("value", 0.0))
                if duration <= 0.0 or start < 0.0:
                    continue
                pitch = int(round(value))
                if not 0 <= pitch <= 127:
                    continue
                notes.append(
                    NoteEvent(
                        pitch=pitch,
                        start=start,
                        end=start + duration,
                        velocity=80,
                        voice=string_index,
                        confidence=1.0,
                        source=source,
                        flags=("reference_annotation",),
                    )
                )
        elif namespace == "beat_position":
            for item in annotation.get("data") or []:
                time_value = float(item.get("time", 0.0))
                if time_value >= 0:
                    beats.append(time_value)
        elif namespace == "tempo":
            for item in annotation.get("data") or []:
                try:
                    tempo_values.append(float(item.get("value")))
                except (TypeError, ValueError):
                    pass
    notes.sort(key=lambda note: (note.start, note.pitch, note.end))
    beat_values = np.unique(np.round(np.asarray(sorted(beats), dtype=np.float64), 6))
    metadata = {
        "file_metadata": data.get("file_metadata", {}),
        "tempo_annotations": tempo_values,
        "string_voice_count": len({note.voice for note in notes}),
        "note_count_per_voice": {
            str(voice): sum(1 for note in notes if note.voice == voice)
            for voice in sorted({note.voice for note in notes})
        },
    }
    return notes, beat_values, metadata


_FIXTURES = {
    "guitarset_solo": (
        "03_BN3-119-G_solo_mic.wav",
        "03_BN3-119-G_solo.jams",
        "GuitarSet 03 · solo · real acoustic guitar",
    ),
    "guitarset_comp": (
        "03_BN3-119-G_comp_mic.wav",
        "03_BN3-119-G_comp.jams",
        "GuitarSet 03 · comping · real chordal guitar",
    ),
}


def load_guitarset_fixture(
    name: str, root: str | Path | None = None
) -> RealFixture:
    if name not in _FIXTURES:
        raise KeyError(f"unknown GuitarSet fixture: {name!r}")
    base = (
        Path(root).expanduser().resolve()
        if root is not None
        else (Path(__file__).resolve().parent.parent / "benchmark_data" / "guitarset")
    )
    audio_name, jams_name, title = _FIXTURES[name]
    audio_path = base / audio_name
    jams_path = base / jams_name
    if not audio_path.is_file() or not jams_path.is_file():
        raise FileNotFoundError(
            f"缺少 GuitarSet 真实标注夹具: {audio_path} / {jams_path}。"
            "请查阅 benchmark_data/guitarset/README.md 获取来源。"
        )
    notes, beats, metadata = load_guitarset_jams(jams_path, source=name)
    duration = float(
        metadata.get("file_metadata", {}).get("duration")
        or (max(note.end for note in notes) if notes else 0.0)
    )
    metadata["fixture_name"] = name
    return RealFixture(
        name=name,
        title=title,
        audio_path=str(audio_path),
        jams_path=str(jams_path),
        notes=notes,
        beat_times=beats,
        duration_s=duration,
        metadata=metadata,
    )


def available_guitarset_fixtures(root: str | Path | None = None) -> list[str]:
    base = (
        Path(root).expanduser().resolve()
        if root is not None
        else (Path(__file__).resolve().parent.parent / "benchmark_data" / "guitarset")
    )
    return [
        name
        for name, (audio, jams, _title) in _FIXTURES.items()
        if (base / audio).is_file() and (base / jams).is_file()
    ]
