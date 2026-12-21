"""Progress reporting, timing and JSON/CSV diagnostics helpers."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np

from .models import NoteEvent, StageProgress, StageReport

ProgressCallback = Callable[[StageProgress], None]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _json_scalar(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "to_dict"):
        return value.to_dict()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serialisable")


def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy/path/dataclass values to plain JSON."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return to_jsonable(value.item())
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_dict"):
        return to_jsonable(value.to_dict())
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serialisable")


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def write_json(path: str | Path, value: Any) -> Path:
    return atomic_write_text(
        path, json.dumps(to_jsonable(value), ensure_ascii=False, indent=2) + "\n"
    )


def write_notes_csv(path: str | Path, notes: Iterable[NoteEvent]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(notes)
    columns = [
        "pitch",
        "start",
        "end",
        "duration",
        "velocity",
        "voice",
        "confidence",
        "source",
        "onset_strength",
        "harmonic_role",
        "voice_confidence",
        "flags",
    ]
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for note in rows:
                payload = note.to_dict()
                payload["duration"] = round(note.duration, 6)
                payload["flags"] = "|".join(note.flags)
                writer.writerow({key: payload.get(key, "") for key in columns})
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


class ProgressReporter:
    """Small wrapper that timestamps progress and invokes a user callback."""

    def __init__(self, callback: ProgressCallback | None = None, *, start_time: float | None = None):
        self.callback = callback
        self.started = time.perf_counter() if start_time is None else start_time
        self.history: list[StageProgress] = []

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def emit(
        self,
        stage: str,
        label: str,
        fraction: float,
        message: str,
        extra: dict[str, Any] | None = None,
    ) -> StageProgress:
        event = StageProgress(
            stage=stage,
            label=label,
            fraction=float(np.clip(fraction, 0.0, 1.0)),
            message=message,
            elapsed_s=self.elapsed,
            extra=dict(extra or {}),
        )
        self.history.append(event)
        if self.callback is not None:
            self.callback(event)
        return event


@dataclass
class StageRecorder:
    stages: list[StageReport]

    @contextmanager
    def stage(self, stage: str, label: str) -> Iterator[dict[str, Any]]:
        details: dict[str, Any] = {}
        started = time.perf_counter()
        try:
            yield details
        finally:
            self.stages.append(
                StageReport(
                    stage=stage,
                    label=label,
                    duration_s=time.perf_counter() - started,
                    details=to_jsonable(details),
                )
            )


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _nvidia_smi() -> dict[str, Any] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        result = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,memory.free,memory.used,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    rows: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        try:
            rows.append(
                {
                    "name": parts[0],
                    "memory_total_mb": float(parts[1]),
                    "memory_free_mb": float(parts[2]),
                    "memory_used_mb": float(parts[3]),
                    "driver": parts[4],
                }
            )
        except ValueError:
            continue
    return {"gpus": rows} if rows else None


def hardware_snapshot() -> dict[str, Any]:
    """Best-effort, side-effect free hardware/software description."""
    memory: dict[str, Any] = {}
    try:
        import psutil

        virtual = psutil.virtual_memory()
        memory = {
            "total_mb": round(virtual.total / (1024**2), 1),
            "available_mb": round(virtual.available / (1024**2), 1),
        }
    except Exception as exc:  # optional observability, never breaks inference
        memory = {"unavailable": f"{type(exc).__name__}: {exc}"}
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "memory": memory,
        "cuda": _nvidia_smi(),
        "versions": {
            name: _package_version(name)
            for name in (
                "numpy",
                "scipy",
                "librosa",
                "soundfile",
                "onnxruntime",
                "onnxruntime-gpu",
                "mido",
                "pretty_midi",
                "torch",
                "psutil",
            )
        },
    }
