"""Reproducible labelled benchmarks for the independent engine."""

from __future__ import annotations

import csv
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import __version__
from .config import RecognitionMode, TranscriptionConfig
from .diagnostics import atomic_write_text, hardware_snapshot, utc_now_iso, write_json
from .evaluation import _matched_pairs, evaluate_transcription, round_metrics
from .models import NoteEvent
from .pipeline import run_pipeline
from .reference_data import (
    GUITARSET_ATTRIBUTION,
    GUITARSET_LICENSE,
    available_guitarset_fixtures,
    load_guitarset_fixture,
)
from .synthetic import SyntheticCase, build_synthetic_suite


def _mismatch_examples(
    reference: Sequence[NoteEvent],
    estimated: Sequence[NoteEvent],
    *,
    onset_tolerance_s: float = 0.05,
    limit: int = 8,
) -> dict[str, list[dict[str, Any]]]:
    pairs = _matched_pairs(reference, estimated, onset_tolerance_s=onset_tolerance_s)
    matched_ref = {i for i, _j in pairs}
    matched_est = {j for _i, j in pairs}
    missing = [
        reference[index].to_dict()
        for index in range(len(reference))
        if index not in matched_ref
    ][:limit]
    extra = [
        estimated[index].to_dict()
        for index in range(len(estimated))
        if index not in matched_est
    ][:limit]
    return {"missing_examples": missing, "extra_or_misaligned_examples": extra}


def _gpu_memory_entry(diagnostics: dict[str, Any]) -> dict[str, Any] | None:
    start = diagnostics.get("hardware_start", {}).get("cuda")
    end = diagnostics.get("hardware_end", {}).get("cuda")
    if not start and not end:
        return None
    return {"before": start, "after": end}


def benchmark_synthetic_cases(
    output_dir: str | Path,
    *,
    base_config: TranscriptionConfig | None = None,
    case_names: Iterable[str] | None = None,
    progress: Any | None = None,
    write_audio: bool = True,
) -> dict[str, Any]:
    """Run labelled synthetic cases through the full engine and score them."""
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    base = base_config or TranscriptionConfig()
    cases = build_synthetic_suite(case_names)
    results: list[dict[str, Any]] = []
    for case_index, case in enumerate(cases):
        if progress is not None:
            progress(case_index, len(cases), case.name, "start")
        values = base.to_dict()
        values.update(case.config_overrides)
        config = TranscriptionConfig.from_mapping(values)
        audio_dir = output / "audio"
        audio_dir.mkdir(exist_ok=True)
        audio_path = audio_dir / f"{case.name}.wav"
        if write_audio or not audio_path.is_file():
            case.write_wav(audio_path)
        case_dir = output / "runs" / case.name
        started = time.perf_counter()
        result = run_pipeline(audio_path, config=config, output_dir=case_dir)
        elapsed = time.perf_counter() - started
        reference = case.reference_notes()
        metrics = evaluate_transcription(
            reference,
            result.notes,
            reference_beats=case.beat_times.tolist(),
            estimated_beats=(
                result.beat_grid.beat_times.tolist()
                if result.beat_grid is not None
                else []
            ),
        )
        metrics = round_metrics(metrics)
        examples = _mismatch_examples(reference, result.notes)
        model_info = None
        if config.mode is RecognitionMode.HIGH_ACCURACY:
            model_info = {
                "id": "basic_pitch_icassp2022_onnx",
                "version": "0.4.0",
                "license": "Apache-2.0",
                "backend": result.pitch_backend,
            }
        else:
            model_info = {
                "id": None,
                "backend": result.pitch_backend,
                "algorithm": "CQT + harmonic KL-NMF (built-in DSP)",
            }
        record: dict[str, Any] = {
            "case": case.name,
            "title": case.title,
            "description": case.description,
            "synthetic_ground_truth": True,
            "config": config.to_dict(),
            "model": model_info,
            "elapsed_s": round(elapsed, 3),
            "engine_elapsed_s": result.diagnostics.get("elapsed_s"),
            "note_count": len(result.notes),
            "reference_note_count": len(reference),
            "metrics": metrics,
            "mismatches": examples,
            "warnings": result.diagnostics.get("warnings", []),
            "gpu_memory": _gpu_memory_entry(result.diagnostics),
            "hardware_end": result.diagnostics.get("hardware_end"),
            "files": result.files,
            "stage_timings": [
                {
                    "stage": stage.stage,
                    "duration_s": round(stage.duration_s, 4),
                }
                for stage in result.stages
            ],
        }
        results.append(record)
        if progress is not None:
            progress(case_index, len(cases), case.name, "done")

    metric_keys = [
        "note_precision",
        "note_recall",
        "note_f1",
        "pitch_accuracy",
        "frame_pitch_f1",
        "onset_error_ms_mean",
        "offset_error_ms_mean",
        "beat_f1",
        "beat_mean_abs_error_ms",
    ]
    summary: dict[str, Any] = {}
    for key in metric_keys:
        values = [
            float(item["metrics"][key])
            for item in results
            if isinstance(item["metrics"].get(key), (int, float))
        ]
        if values:
            summary[key] = {
                "mean": round(float(np.mean(values)), 5),
                "median": round(float(np.median(values)), 5),
                "min": round(float(np.min(values)), 5),
                "max": round(float(np.max(values)), 5),
                "cases": len(values),
            }
    report: dict[str, Any] = {
        "report_type": "synthetic_labelled_benchmark",
        "created_at": utc_now_iso(),
        "engine_version": __version__,
        "platform": platform.platform(),
        "base_config": base.to_dict(),
        "note_metric_definition": (
            "Exact MIDI pitch and absolute onset error <= 50 ms, one-to-one matching; "
            "offsets are measured separately. pitch_accuracy is active-pitch-frame IoU at 10 ms."
        ),
        "warning": (
            "These are generated additive harmonic mixtures with exact labels. "
            "They verify the implementation and catch regressions but are not evidence "
            "of accuracy on commercial recordings or dense real-world mixes."
        ),
        "case_count": len(results),
        "summary": summary,
        "cases": results,
        "hardware": hardware_snapshot(),
    }
    write_json(output / "benchmark_results.json", report)
    _write_markdown(output / "benchmark_report.md", report)
    _write_csv(output / "benchmark_results.csv", results)
    return report


def _write_csv(path: Path, results: Sequence[dict[str, Any]]) -> None:
    columns = [
        "case",
        "note_precision",
        "note_recall",
        "note_f1",
        "pitch_accuracy",
        "onset_error_ms_mean",
        "offset_error_ms_mean",
        "beat_f1",
        "elapsed_s",
        "note_count",
        "reference_note_count",
    ]
    import io

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for record in results:
        row = {"case": record["case"], "elapsed_s": record["elapsed_s"]}
        row.update(record["metrics"])
        row["note_count"] = record["note_count"]
        row["reference_note_count"] = record["reference_note_count"]
        writer.writerow({key: row.get(key, "") for key in columns})
    atomic_write_text(path, stream.getvalue())


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# 新多声部引擎：合成标注基准结果",
        "",
        f"- 生成时间：{report['created_at']}",
        f"- 引擎版本：{report['engine_version']}",
        f"- 平台：{report['platform']}",
        f"- 用例数：{report['case_count']}",
        "",
        "> 这些是带有精确标注的加性谐波合成音频，仅用于验证实现和回归。",
        "> 它们不能证明商业录音或密集真实混音上的准确率。",
        "",
        "| 用例 | 音符 P | 音符 R | 音符 F1 | 音高帧 IoU | Onset 平均误差 ms | Offset 平均误差 ms | Beat F1 | 耗时 s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in report["cases"]:
        m = item["metrics"]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{item['title']} (`{item['case']}`)",
                    _fmt(m.get("note_precision")),
                    _fmt(m.get("note_recall")),
                    _fmt(m.get("note_f1")),
                    _fmt(m.get("pitch_accuracy")),
                    _fmt(m.get("onset_error_ms_mean"), 1),
                    _fmt(m.get("offset_error_ms_mean"), 1),
                    _fmt(m.get("beat_f1")),
                    _fmt(item.get("elapsed_s"), 2),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "音符 P/R/F1 采用精确 MIDI 音高 + 起始时间误差 ≤ 50 ms 的一对一匹配；"
            "结束时间误差单独统计。音高帧 IoU 是 10 ms 网格上的活动音高帧交并比。",
            "",
            "## 汇总",
            "",
        ]
    )
    for key, values in report["summary"].items():
        lines.append(
            f"- `{key}`：均值 {values['mean']:.4f}，中位数 {values['median']:.4f}，"
            f"范围 {values['min']:.4f}–{values['max']:.4f}"
        )
    lines.extend(["", "## 配置与硬件", "", "```json"])
    lines.append(
        json.dumps(
            {
                "base_config": report["base_config"],
                "hardware": report["hardware"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    lines.append("```")
    lines.append("")
    atomic_write_text(path, "\n".join(lines))


def benchmark_real_fixture(
    output_dir: str | Path,
    fixture_name: str,
    *,
    fixture_root: str | Path | None = None,
    config: TranscriptionConfig | None = None,
    progress: Any | None = None,
) -> dict[str, Any]:
    """Run one real, licensed labelled GuitarSet recording."""
    fixture = load_guitarset_fixture(fixture_name, fixture_root)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg = config or TranscriptionConfig()
    if progress is not None:
        progress(0, 1, fixture.name, "start")
    started = time.perf_counter()
    result = run_pipeline(
        fixture.audio_path, config=cfg, output_dir=output / "runs" / fixture.name
    )
    elapsed = time.perf_counter() - started
    metrics = evaluate_transcription(
        fixture.notes,
        result.notes,
        reference_beats=fixture.beat_times.tolist(),
        estimated_beats=(
            result.beat_grid.beat_times.tolist() if result.beat_grid is not None else []
        ),
    )
    record: dict[str, Any] = {
        "fixture": fixture.summary(),
        "real_audio": True,
        "ground_truth_source": "GuitarSet JAMS per-string note_midi + beat_position",
        "license": GUITARSET_LICENSE,
        "attribution": GUITARSET_ATTRIBUTION,
        "config": cfg.to_dict(),
        "elapsed_s": round(elapsed, 3),
        "metrics": round_metrics(metrics),
        "mismatches": _mismatch_examples(fixture.notes, result.notes),
        "note_count": len(result.notes),
        "reference_note_count": len(fixture.notes),
        "model": {
            "backend": result.pitch_backend,
            "version": "0.4.0" if cfg.mode is RecognitionMode.HIGH_ACCURACY else None,
        },
        "warnings": result.diagnostics.get("warnings", []),
        "gpu_memory": _gpu_memory_entry(result.diagnostics),
        "files": result.files,
        "stage_timings": [
            {"stage": stage.stage, "duration_s": round(stage.duration_s, 4)}
            for stage in result.stages
        ],
    }
    report = {
        "report_type": "real_labelled_fixture",
        "created_at": utc_now_iso(),
        "engine_version": __version__,
        "result": record,
        "hardware": hardware_snapshot(),
        "note_metric_definition": (
            "Exact rounded MIDI pitch and onset error <= 50 ms, one-to-one; "
            "GuitarSet JAMS annotation timing/rounding is not error-free."
        ),
    }
    write_json(output / f"real_{fixture.name}_results.json", report)
    return report


def benchmark_guitarset_fixtures(
    output_dir: str | Path,
    *,
    fixture_root: str | Path | None = None,
    config: TranscriptionConfig | None = None,
    names: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Evaluate every bundled real GuitarSet fixture and write one summary."""
    available = available_guitarset_fixtures(fixture_root)
    requested = list(names) if names is not None else list(available)
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise ValueError(
            f"Unknown or unavailable GuitarSet fixture(s): {unknown}; "
            f"available/valid names: {available}"
        )
    if not requested:
        raise ValueError(
            "No GuitarSet fixtures available; check benchmark_data/guitarset/README.md"
        )
    selected = requested
    records: list[dict[str, Any]] = []
    output = Path(output_dir).expanduser().resolve()
    for name in selected:
        one = benchmark_real_fixture(
            output, name, fixture_root=fixture_root, config=config
        )
        records.append(one["result"])
    report: dict[str, Any] = {
        "report_type": "real_guitarset_fixtures",
        "created_at": utc_now_iso(),
        "engine_version": __version__,
        "licence": GUITARSET_LICENSE,
        "attribution": GUITARSET_ATTRIBUTION,
        "warning": (
            "Real acoustic guitar with official GuitarSet annotations. "
            "It is not a commercial dense-pop mix; JAMS annotations themselves "
            "and rounded pitches are imperfect."
        ),
        "hardware": hardware_snapshot(),
        "fixtures": records,
    }
    write_json(output / "real_guitarset_summary.json", report)
    lines = [
        "# 新引擎：真实 GuitarSet 标注夹具结果",
        "",
        f"- 生成时间：{report['created_at']}",
        f"- 许可证与署名：{report['licence']} — {report['attribution']}",
        "",
        "| 夹具 | 音符 P | 音符 R | 音符 F1 | 音高帧 IoU | Onset 平均误差 ms | Offset 平均误差 ms | Beat F1 | 耗时 s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in records:
        m = item["metrics"]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{item['fixture']['title']} (`{item['fixture']['name']}`)",
                    _fmt(m.get("note_precision")),
                    _fmt(m.get("note_recall")),
                    _fmt(m.get("note_f1")),
                    _fmt(m.get("pitch_accuracy")),
                    _fmt(m.get("onset_error_ms_mean"), 1),
                    _fmt(m.get("offset_error_ms_mean"), 1),
                    _fmt(m.get("beat_f1")),
                    _fmt(item.get("elapsed_s"), 2),
                ]
            )
            + " |"
        )
    lines.extend(["", "> " + report["warning"], ""])
    atomic_write_text(output / "real_guitarset_report.md", "\n".join(lines))
    return report
