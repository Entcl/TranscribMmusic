"""Command line interface for the independent engine and its benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .config import (
    BeatMode,
    CleanupMode,
    QuantizationMode,
    RecognitionMode,
    RhythmGrid,
    TranscriptionConfig,
)
from .errors import TranscriptionEngineError
from .model_manager import MODEL_REGISTRY, ModelManager


def _build_config(args: argparse.Namespace) -> TranscriptionConfig:
    quantize = getattr(args, "quantize", "off")
    grid = getattr(args, "grid", "auto")
    bpm = getattr(args, "bpm", None)
    return TranscriptionConfig(
        mode=RecognitionMode(getattr(args, "mode", "high_accuracy")),
        polyphonic=not bool(getattr(args, "no_polyphony", False)),
        source_separation=bool(getattr(args, "separate", False)),
        beat_mode=BeatMode.MANUAL if bpm is not None else BeatMode.AUTO,
        manual_bpm=float(bpm) if bpm is not None else None,
        quantization=QuantizationMode(quantize),
        rhythm_grid=RhythmGrid(grid),
        cleanup_mode=CleanupMode(getattr(args, "cleanup", "light")),
        pitch_confidence_threshold=float(getattr(args, "threshold", 0.5)),
        min_note_duration_s=float(getattr(args, "min_duration", 0.05)),
        voice_count=getattr(args, "voices", None),
        device=str(getattr(args, "device", "auto")),
        model_dir=getattr(args, "model_dir", None),
        download_timeout_s=float(getattr(args, "download_timeout", 900.0)),
        max_audio_seconds=getattr(args, "max_seconds", None),
    )


class _ProgressPrinter:
    def __init__(self, *, quiet: bool = False):
        self.quiet = quiet
        self._last_stage = ""
        self._last_decile = -1

    def __call__(self, event) -> None:
        if self.quiet:
            return
        decile = int(event.fraction * 20)
        if event.stage != self._last_stage or decile != self._last_decile:
            print(
                f"[{event.fraction * 100:5.1f}%] {event.label}: {event.message}",
                file=sys.stderr,
                flush=True,
            )
            self._last_stage = event.stage
            self._last_decile = decile


def _add_transcribe_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("audio", type=Path, help="输入音频（WAV/FLAC/OGG/MP3；M4A 需 FFmpeg）")
    parser.add_argument("--output-dir", type=Path, default=None, help="输出目录（默认 outputs/auto）")
    parser.add_argument("--mode", choices=["fast", "high_accuracy"], default="high_accuracy")
    parser.add_argument("--threshold", type=float, default=0.5, help="音高置信度阈值（快速模式建议 0.2–0.3）")
    parser.add_argument("--min-duration", type=float, default=0.05, help="最短音符时长（秒）")
    parser.add_argument("--no-polyphony", action="store_true", help="关闭多声部，只保留单线条")
    parser.add_argument("--separate", action="store_true", help="启用 HPSS 谐波/打击乐分解（不是分轨）")
    parser.add_argument("--quantize", choices=["off", "light", "medium", "strong"], default="off")
    parser.add_argument(
        "--cleanup",
        choices=["off", "light", "medium"],
        default="light",
        help="疑似误识别清理强度（默认 light；只生成独立清理版，不改 raw.mid）",
    )
    parser.add_argument(
        "--grid", choices=["auto", "quarter", "eighth", "sixteenth", "triplet"], default="auto"
    )
    parser.add_argument("--bpm", type=float, default=None, help="手动 BPM（默认自动检测）")
    parser.add_argument("--voices", type=int, default=None, help="固定声部数（默认自动）")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--model-dir", type=Path, default=None, help="统一模型缓存目录")
    parser.add_argument("--download-timeout", type=float, default=900.0, help="模型下载总超时（秒）")
    parser.add_argument("--max-seconds", type=float, default=None, help="只处理开头 N 秒")
    parser.add_argument("--quiet", action="store_true", help="不打印进度")
    parser.add_argument("--debug", action="store_true", help="异常时打印完整 traceback")


def _run_transcribe(args: argparse.Namespace) -> int:
    from .pipeline import run_pipeline

    try:
        config = _build_config(args)
        result = run_pipeline(
            args.audio,
            config=config,
            output_dir=args.output_dir,
            progress=_ProgressPrinter(quiet=args.quiet),
        )
    except TranscriptionEngineError as exc:
        print(f"转录失败: {exc}", file=sys.stderr)
        if args.debug:
            traceback.print_exc()
        return 1
    except Exception as exc:
        print(f"转录失败（未预期异常）: {type(exc).__name__}: {exc}", file=sys.stderr)
        if args.debug:
            traceback.print_exc()
        return 1
    bpm = f"{result.beat_grid.bpm:.1f}" if result.beat_grid is not None else "未知"
    print(f"完成：{len(result.notes)} 个音符，{bpm} BPM，输出目录 {result.output_dir}")
    cleanup = result.cleanup
    if cleanup is not None:
        print(
            f"误识别清理[{cleanup.mode}]：清理前 {cleanup.before_count} → "
            f"清理后 {cleanup.after_count} 个音符"
            f"（过滤 {cleanup.removed_count}，疑似标记保留 {cleanup.suspect_marked_count}）"
        )
        for item in cleanup.filtered_notes:
            print(
                f"  过滤音符: 音高 {item['pitch']}，时间 {item['start']:.3f}–"
                f"{item['end']:.3f}s，置信度 {item['confidence']:.3f}，"
                f"原因: {item['reason']}"
            )
    for label, key in (
        ("原始 MIDI", "raw_midi"),
        ("清理版 MIDI", "cleaned_midi"),
        ("清理报告 JSON", "cleanup_report_json"),
        ("清理后音符 CSV", "notes_cleaned_csv"),
        ("量化 MIDI", "quantized_midi"),
        ("音符 CSV", "notes_raw_csv"),
        ("诊断 JSON", "diagnostics_json"),
        ("结果 JSON", "result_json"),
    ):
        value = result.files.get(key)
        if value:
            print(f"  {label}: {value}")
    if result.quantization is not None and not result.quantization.applied:
        print(f"  量化未执行: {result.quantization.reason}")
    for warning in result.diagnostics.get("warnings", []):
        print(f"  警告: {warning}")
    return 0


def _run_models(args: argparse.Namespace) -> int:
    manager = ModelManager(args.model_dir, default_download_timeout_s=args.download_timeout)
    if args.models_action == "list":
        for model_id, spec in MODEL_REGISTRY.items():
            status = manager.verify(model_id)
            print(
                f"{model_id}: {'OK' if status.valid else 'MISSING/INVALID'} · "
                f"{spec.size_bytes:,} bytes · {spec.license}\n"
                f"  {spec.display_name}\n  {status.path}\n  {status.reason}"
            )
        print(f"模型缓存目录: {manager.root}")
        return 0
    if args.models_action == "verify":
        failed = False
        for model_id in MODEL_REGISTRY:
            status = manager.verify(model_id)
            print(json.dumps(status.to_dict(), ensure_ascii=False, indent=2))
            failed = failed or not status.valid
        return 1 if failed else 0
    if args.models_action == "download":
        try:
            path = manager.ensure_model(
                args.model_id,
                timeout_s=args.download_timeout,
                progress=lambda item: print(
                    f"{item.percent:5.1f}% {item.bytes_downloaded:,}/{item.total_bytes:,} bytes "
                    f"{item.speed_bps / 1024:.0f} KiB/s",
                    file=sys.stderr,
                ),
            )
            print(path)
            return 0
        except Exception as exc:
            print(f"模型下载/校验失败: {exc}", file=sys.stderr)
            return 1
    return 0


def _run_benchmark(args: argparse.Namespace) -> int:
    from .benchmark import (
        benchmark_guitarset_fixtures,
        benchmark_synthetic_cases,
    )

    config = _build_config(args)
    output = args.output_dir or Path("benchmark_outputs") / args.suite
    try:
        if args.suite in {"synthetic", "all"}:
            names = args.cases.split(",") if args.cases else None
            report = benchmark_synthetic_cases(
                output / "synthetic",
                base_config=config,
                case_names=names,
                progress=lambda i, n, name, state: print(
                    f"[{i + 1}/{n}] {name} {state}", file=sys.stderr, flush=True
                )
                if state == "start"
                else None,
            )
            print(
                "synthetic mean note F1 =",
                report["summary"].get("note_f1", {}).get("mean"),
                "· report:",
                output / "synthetic" / "benchmark_report.md",
            )
        if args.suite in {"real", "all"}:
            fixtures = args.fixtures.split(",") if args.fixtures else None
            report = benchmark_guitarset_fixtures(
                output / "real", config=config, names=fixtures
            )
            for item in report["fixtures"]:
                print(
                    item["fixture"]["name"],
                    "mean note F1 =",
                    item["metrics"].get("note_f1"),
                    "beat F1 =",
                    item["metrics"].get("beat_f1"),
                )
            print("real report:", output / "real" / "real_guitarset_report.md")
    except Exception as exc:
        print(f"基准运行失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        if args.debug:
            traceback.print_exc()
        return 1
    return 0


def _run_ab(args: argparse.Namespace) -> int:
    from .ab_compare import AB_MODES, run_cleanup_ab

    try:
        config = _build_config(args)
        bundle = run_cleanup_ab(
            args.audio,
            config=config,
            output_dir=args.output_dir,
            progress=_ProgressPrinter(quiet=args.quiet),
            overwrite=bool(args.overwrite),
        )
    except Exception as exc:
        print(f"A/B 对比失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        if args.debug:
            traceback.print_exc()
        return 1
    report = bundle["report"]
    print("清理 A/B 对照（同一音源、同一识别结果；原始 MIDI 不覆盖）")
    for mode in AB_MODES:
        item = report["modes"][mode]
        stats = item["stats"]
        pitch_range = stats["pitch_range"]
        duration = stats["duration_s"]
        print(
            f"  {mode:6s}: 音符 {stats['note_count']}，声部 {stats['voice_count']}，"
            f"音域 {pitch_range['min_name'] or '—'}–{pitch_range['max_name'] or '—'}"
            f"（{pitch_range['min']}–{pitch_range['max']}），"
            f"时长中位数 {duration['median']} s，过滤 {item['removed_count']}，"
            f"疑似标记保留 {item['suspect_marked_count']}"
        )
        for filtered in item["filtered_notes"]:
            clip = (filtered.get("audition_clip") or {}).get("file", "")
            print(
                f"    过滤: MIDI {filtered['pitch']} ({filtered['pitch_name']}) "
                f"{filtered['start']:.3f}–{filtered['end']:.3f}s "
                f"codes={','.join(filtered['codes'])} 原因: {filtered['reason']}"
                + (f" 局部试听: {clip}" if clip else "")
            )
    print(f"  A/B 报告: {bundle['report_path']}")
    for mode in AB_MODES:
        print(f"  {mode} MIDI: {bundle['midi_paths'][mode]}")
        rendered = bundle.get("rendered", {}).get(mode)
        if rendered:
            print(f"  {mode} 试听渲染: {rendered['path']}")
    return 0


def _run_piano_benchmark(args: argparse.Namespace) -> int:
    from .piano_suite import run_piano_regression

    try:
        config = TranscriptionConfig(
            mode=RecognitionMode(args.mode),
            pitch_confidence_threshold=float(args.threshold),
            min_note_duration_s=float(args.min_duration),
            device=str(args.device),
            model_dir=args.model_dir,
            download_timeout_s=float(args.download_timeout),
        )
        output = args.output_dir or Path("piano_benchmark_outputs")
        report = run_piano_regression(
            output,
            suite=args.suite,
            base_config=config,
            case_names=args.cases.split(",") if args.cases else None,
            fixture_names=args.fixtures.split(",") if args.fixtures else None,
            progress=lambda i, n, name, state: print(
                f"[{i + 1}/{n}] {name} {state}", file=sys.stderr, flush=True
            )
            if state == "start"
            else None,
        )
    except Exception as exc:
        print(f"钢琴回归运行失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        if args.debug:
            traceback.print_exc()
        return 1
    synthetic = report.get("synthetic")
    real = report.get("real")
    if synthetic is not None:
        mode_metrics = synthetic["summary"]["mode_metrics"]
        print(
            "合成钢琴组（仅合成内部均值，不与真实混算）:",
            f"off F1={mode_metrics['off']['note_f1']['mean']}",
            f"light F1={mode_metrics['light']['note_f1']['mean']}",
            f"medium F1={mode_metrics['medium']['note_f1']['mean']}",
            f"Beat F1={mode_metrics['off']['beat_f1']['mean']}",
        )
    if real is not None:
        mode_metrics = real["summary"]["mode_metrics"]
        print(
            "真实钢琴组（仅真实夹具内部均值，不与合成混算）:",
            f"off F1={mode_metrics['off']['note_f1']['mean']}",
            f"light F1={mode_metrics['light']['note_f1']['mean']}",
            f"medium F1={mode_metrics['medium']['note_f1']['mean']}",
            f"Beat F1={mode_metrics['off']['beat_f1']['mean']}",
        )
    print("报告:", Path(output) / "piano_report.md")
    print("结果 JSON:", Path(output) / "piano_results.json")
    return 0


def _run_piano_recall_diagnostics(args: argparse.Namespace) -> int:
    from .piano_recall_diagnostics import run_piano_recall_diagnostics

    try:
        config = TranscriptionConfig(
            mode=RecognitionMode(args.mode),
            pitch_confidence_threshold=float(args.threshold),
            min_note_duration_s=float(args.min_duration),
            device=str(args.device),
            model_dir=args.model_dir,
            download_timeout_s=float(args.download_timeout),
        )
        output = args.output_dir or Path("piano_recall_diagnostics_outputs")
        baseline = args.baseline
        if baseline is None:
            baseline = (
                Path(__file__).resolve().parent.parent
                / "docs"
                / "benchmarks"
                / "piano_real_results.json"
            )
        report = run_piano_recall_diagnostics(
            output,
            config=config,
            fixture_names=args.fixtures.split(",") if args.fixtures else None,
            progress=lambda i, n, name, state: print(
                f"[{i + 1}/{n}] {name} {state}", file=sys.stderr, flush=True
            )
            if state == "start"
            else None,
            baseline_path=baseline,
        )
    except Exception as exc:
        print(f"真实钢琴漏音诊断运行失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        if args.debug:
            traceback.print_exc()
        return 1
    aggregate = report["aggregate"]
    print(
        "真实钢琴漏音诊断（仅真实夹具，不与合成混算）:",
        f"参考={aggregate['reference_notes']}",
        f"正确={aggregate['matched_notes']}",
        f"漏检={aggregate['missed_reference_notes']}",
        f"多余={aggregate['extra_estimated_notes']}",
    )
    print("报告:", Path(output) / "piano_recall_diagnostics_report.md")
    print("结果 JSON:", Path(output) / "piano_recall_diagnostics.json")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m transcription_engine",
        description="独立的多声部自动扒谱引擎（保留原始时间，量化可选）",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    transcribe = subparsers.add_parser("transcribe", help="把音频转成 MIDI 与结果 JSON/CSV")
    _add_transcribe_options(transcribe)
    transcribe.set_defaults(handler=_run_transcribe)

    models = subparsers.add_parser("models", help="查看/校验/下载模型缓存")
    models.add_argument("models_action", choices=["list", "verify", "download"])
    models.add_argument("--model-id", default="basic_pitch_icassp2022_onnx")
    models.add_argument("--model-dir", type=Path, default=None)
    models.add_argument("--download-timeout", type=float, default=900.0)
    models.set_defaults(handler=_run_models)

    benchmark = subparsers.add_parser("benchmark", help="在合成标注/真实 GuitarSet 夹具上评估")
    benchmark.add_argument("--suite", choices=["synthetic", "real", "all"], default="all")
    benchmark.add_argument("--output-dir", type=Path, default=None)
    benchmark.add_argument("--cases", default=None, help="逗号分隔的合成用例名")
    benchmark.add_argument("--fixtures", default=None, help="逗号分隔的真实夹具名")
    benchmark.add_argument("--mode", choices=["fast", "high_accuracy"], default="high_accuracy")
    benchmark.add_argument("--threshold", type=float, default=0.5)
    benchmark.add_argument("--min-duration", type=float, default=0.05)
    benchmark.add_argument(
        "--cleanup", choices=["off", "light", "medium"], default="light"
    )
    benchmark.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    benchmark.add_argument("--model-dir", type=Path, default=None)
    benchmark.add_argument("--download-timeout", type=float, default=900.0)
    benchmark.add_argument("--debug", action="store_true")
    benchmark.set_defaults(handler=_run_benchmark)

    ab = subparsers.add_parser(
        "ab", help="同一音源生成 原始/off、light、medium 三种清理结果并输出 A/B 对照"
    )
    _add_transcribe_options(ab)
    ab.add_argument(
        "--overwrite",
        action="store_true",
        help="明确允许覆盖同一输出目录中已有的 base/ 与 ab/ 生成物",
    )
    ab.set_defaults(handler=_run_ab)

    piano = subparsers.add_parser(
        "piano-benchmark", help="运行钢琴专项合成/真实回归测试并生成独立报告"
    )
    piano.add_argument("--suite", choices=["all", "synthetic", "real"], default="all")
    piano.add_argument("--output-dir", type=Path, default=None)
    piano.add_argument("--cases", default=None, help="逗号分隔的合成钢琴用例名")
    piano.add_argument("--fixtures", default=None, help="逗号分隔的真实钢琴夹具名")
    piano.add_argument("--mode", choices=["fast", "high_accuracy"], default="high_accuracy")
    piano.add_argument("--threshold", type=float, default=0.5)
    piano.add_argument("--min-duration", type=float, default=0.05)
    piano.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    piano.add_argument("--model-dir", type=Path, default=None)
    piano.add_argument("--download-timeout", type=float, default=900.0)
    piano.add_argument("--debug", action="store_true")
    piano.set_defaults(handler=_run_piano_benchmark)

    recall = subparsers.add_parser(
        "piano-recall-diagnostics",
        help="对真实钢琴夹具做一对一的漏音诊断、分类及音频/激活证据分析",
    )
    recall.add_argument("--fixtures", default=None, help="逗号分隔的真实夹具名")
    recall.add_argument("--output-dir", type=Path, default=None)
    recall.add_argument("--mode", choices=["fast", "high_accuracy"], default="high_accuracy")
    recall.add_argument("--threshold", type=float, default=0.5)
    recall.add_argument("--min-duration", type=float, default=0.05)
    recall.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    recall.add_argument("--model-dir", type=Path, default=None)
    recall.add_argument("--download-timeout", type=float, default=900.0)
    recall.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="与已提交的真实钢琴基线 JSON 做宏平均对比（默认 docs/benchmarks/piano_real_results.json）",
    )
    recall.add_argument("--debug", action="store_true")
    recall.set_defaults(handler=_run_piano_recall_diagnostics)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    # When stdout/stderr are redirected (tests, logs), emit UTF-8 so Chinese
    # messages are not mangled by the legacy Windows code page.
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "isatty") and not stream.isatty():
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    arguments = list(sys.argv[1:] if argv is None else argv)
    # Convenience shorthand: `python -m transcription_engine audio.wav` means
    # `transcribe audio.wav`; explicit subcommands remain available.
    if arguments and arguments[0] not in {
        "transcribe",
        "models",
        "benchmark",
        "ab",
        "piano-benchmark",
        "piano-recall-diagnostics",
    } and arguments[0] not in {
        "-h",
        "--help",
        "--version",
    }:
        arguments.insert(0, "transcribe")
    parser = build_parser()
    args = parser.parse_args(arguments)
    return int(args.handler(args))
