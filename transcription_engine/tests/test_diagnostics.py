from __future__ import annotations

import json
from enum import Enum
from pathlib import Path

import numpy as np

from transcription_engine.diagnostics import (
    ProgressReporter,
    StageRecorder,
    atomic_write_text,
    hardware_snapshot,
    write_json,
    write_notes_csv,
)
from transcription_engine.models import NoteEvent


class _SampleEnum(str, Enum):
    VALUE = "value"


def test_progress_reporter_timestamps_clips_and_records_history():
    events = []
    reporter = ProgressReporter(events.append, start_time=0.0)
    first = reporter.emit("stage", "标签", -1.0, "开始")
    second = reporter.emit("stage", "标签", 1.5, "结束", {"x": 1})
    assert first.fraction == 0.0
    assert second.fraction == 1.0
    assert second.extra == {"x": 1}
    assert events == [first, second]
    assert len(reporter.history) == 2
    assert first.elapsed_s >= 0


def test_stage_recorder_records_even_when_stage_raises():
    recorder = StageRecorder(stages=[])
    with recorder.stage("one", "One") as details:
        details["value"] = 3
    assert recorder.stages[0].stage == "one"
    assert recorder.stages[0].details == {"value": 3}
    try:
        with recorder.stage("bad", "Bad") as details:
            details["value"] = 4
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert [item.stage for item in recorder.stages] == ["one", "bad"]
    assert recorder.stages[1].details["value"] == 4


def test_json_and_csv_helpers_serialise_numpy_enums_paths_atomically(tmp_path):
    value = {
        "array": np.array([1, 2, 3]),
        "scalar": np.float32(1.5),
        "path": tmp_path / "x.json",
        "enum": _SampleEnum.VALUE,
        "not_finite": float("nan"),
    }
    path = write_json(tmp_path / "data.json", value)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["array"] == [1, 2, 3]
    assert loaded["scalar"] == 1.5
    assert loaded["path"].endswith("x.json")
    assert loaded["enum"] == "value"
    assert loaded["not_finite"] is None
    atomic_write_text(tmp_path / "plain.txt", "hello\n")
    assert (tmp_path / "plain.txt").read_text(encoding="utf-8") == "hello\n"

    csv_path = write_notes_csv(
        tmp_path / "notes.csv",
        [NoteEvent(60, 0.2, 0.5, voice=1, flags=("frame_only",))],
    )
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("pitch,start,end,duration,velocity,voice,confidence")
    assert "60,0.2,0.5,0.3" in lines[1]
    assert "frame_only" in lines[1]


def test_hardware_snapshot_has_expected_shape():
    snapshot = hardware_snapshot()
    assert "platform" in snapshot and "python" in snapshot
    assert "versions" in snapshot
    assert isinstance(snapshot["versions"], dict)
    assert snapshot["cpu_count"] is None or snapshot["cpu_count"] >= 1
