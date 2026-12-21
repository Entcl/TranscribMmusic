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
    for label, key in (
        ("原始 MIDI", "raw_midi"),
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
    benchmark.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    benchmark.add_argument("--model-dir", type=Path, default=None)
    benchmark.add_argument("--download-timeout", type=float, default=900.0)
    benchmark.add_argument("--debug", action="store_true")
    benchmark.set_defaults(handler=_run_benchmark)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    # Convenience shorthand: `python -m transcription_engine audio.wav` means
    # `transcribe audio.wav`; explicit subcommands remain available.
    if arguments and arguments[0] not in {"transcribe", "models", "benchmark"} and arguments[0] not in {
        "-h",
        "--help",
        "--version",
    }:
        arguments.insert(0, "transcribe")
    parser = build_parser()
    args = parser.parse_args(arguments)
    return int(args.handler(args))
