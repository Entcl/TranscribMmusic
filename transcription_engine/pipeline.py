"""End-to-end orchestration for the independent transcription engine."""

from __future__ import annotations

import csv
import io
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import __version__
from .audio_loader import AudioData, load_audio
from .beat_tracking import track_beats
from .config import RecognitionMode, TranscriptionConfig
from .diagnostics import (
    ProgressCallback,
    ProgressReporter,
    StageRecorder,
    atomic_write_text,
    hardware_snapshot,
    to_jsonable,
    utc_now_iso,
    write_json,
    write_notes_csv,
)
from .errors import (
    BeatTrackingError,
    MidiValidationError,
    StageExecutionError,
    TranscriptionEngineError,
)
from .event_fusion import fuse_note_events
from .midi_export import export_midi
from .midi_validation import validate_midi
from .model_manager import BASIC_PITCH_ONNX, ModelManager, DownloadProgress
from .note_cleanup import cleanup_notes
from .note_detection import decode_from_analysis
from .onset_detection import combine_onset_envelopes, detect_onsets
from .pitch_detection import create_pitch_backend
from .preprocessing import ANALYSIS_SAMPLE_RATE, preprocess_audio
from .quantization import quantize_notes
from .separation import separate_hpss
from .voice_assignment import assign_voices, compute_note_timbres

GENERATED_OUTPUT_NAMES = (
    "raw.mid",
    "cleaned.mid",
    "quantized.mid",
    "notes_raw.json",
    "notes_raw.csv",
    "notes_cleaned.json",
    "notes_cleaned.csv",
    "notes_quantized.json",
    "notes_quantized.csv",
    "cleanup_report.json",
    "beats.csv",
    "diagnostics.json",
    "result.json",
)


def _safe_stem(value: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return stem[:60] or "audio"


def _beat_csv_text(beat_grid) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["beat_index", "time_s", "is_downbeat"])
    downbeats = set(np.round(np.asarray(beat_grid.downbeats), 6).tolist())
    for index, time_s in enumerate(beat_grid.beat_times):
        writer.writerow(
            [index, f"{float(time_s):.6f}", int(round(float(time_s), 6) in downbeats)]
        )
    return stream.getvalue()


class TranscriptionEngine:
    """One configured engine instance; safe to reuse (no mutable run state)."""

    def __init__(
        self,
        config: TranscriptionConfig | None = None,
        *,
        model_manager: ModelManager | None = None,
    ):
        self.config = config or TranscriptionConfig()
        if not isinstance(self.config, TranscriptionConfig):
            raise TypeError("config must be a TranscriptionConfig")
        self.model_manager = model_manager

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        output_dir: str | Path | None = None,
        progress: ProgressCallback | None = None,
    ):
        config = self.config
        input_path = Path(audio_path).expanduser().resolve()
        started = time.perf_counter()
        reporter = ProgressReporter(progress, start_time=started)
        stages: list[Any] = []
        recorder = StageRecorder(stages)
        warnings: list[str] = []
        hardware_start = hardware_snapshot()
        current_stage = "audio_load"

        if output_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out = (
                Path.cwd()
                / "engine_outputs"
                / f"{timestamp}_{_safe_stem(input_path.stem)}"
            ).resolve()
        else:
            out = Path(output_dir).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        files: dict[str, str] = {}

        def emit(
            stage: str,
            label: str,
            fraction: float,
            message: str,
            extra: dict[str, Any] | None = None,
        ) -> None:
            reporter.emit(stage, label, fraction, message, extra=extra)

        try:
            current_stage = "prepare"
            # Reusing an --output-dir must not leave quantized/beat files from a
            # previous run that contradict the current result. Only remove the
            # engine's own known filenames, never unrelated user files.
            for name in GENERATED_OUTPUT_NAMES:
                candidate = out / name
                if candidate.is_file():
                    candidate.unlink()
            # 1. Decode audio -------------------------------------------------
            current_stage = "audio_load"
            with recorder.stage("audio_load", "读取音频") as details:
                emit("audio_load", "读取音频", 0.0, f"读取 {input_path.name}")
                audio: AudioData = load_audio(
                    input_path,
                    target_sample_rate=ANALYSIS_SAMPLE_RATE,
                    mono=True,
                    max_seconds=config.max_audio_seconds,
                )
                details.update(
                    {
                        "source_sample_rate": audio.original_sample_rate,
                        "sample_rate": audio.sample_rate,
                        "channels": audio.original_channels,
                        "duration_s": audio.duration_s,
                        "format": audio.source_format,
                        "metadata": audio.metadata,
                    }
                )
                emit(
                    "audio_load",
                    "读取音频",
                    0.04,
                    f"音频 {audio.duration_s:.2f}s · {audio.sample_rate} Hz",
                    {"duration_s": audio.duration_s},
                )

            # 2. Preprocess ---------------------------------------------------
            current_stage = "preprocess"
            with recorder.stage("preprocess", "音频预处理") as details:
                emit("preprocess", "音频预处理", 0.04, "去直流、高通、峰值归一化")
                pre = preprocess_audio(
                    audio,
                    target_sample_rate=ANALYSIS_SAMPLE_RATE,
                    highpass_hz=30.0,
                    normalize_peak=0.95,
                    max_seconds=config.max_audio_seconds,
                )
                warnings.extend(pre.warnings)
                details.update(
                    {
                        "sample_rate": pre.sample_rate,
                        "duration_s": pre.duration_s,
                        "peak_before": pre.peak_before,
                        "peak_after": pre.peak_after,
                        "dc_offset": pre.dc_offset,
                        "highpass_hz": pre.highpass_hz,
                        "warnings": list(pre.warnings),
                    }
                )
                emit(
                    "preprocess",
                    "音频预处理",
                    0.08,
                    f"预处理完成，峰值 {pre.peak_after:.3f}",
                )

            # 3. Optional HPSS ------------------------------------------------
            current_stage = "separation"
            with recorder.stage("separation", "可选谐波/打击乐分解") as details:
                emit(
                    "separation",
                    "可选音源分离",
                    0.08,
                    "启用 HPSS（仅谐波/瞬态分解，不是分轨）"
                    if config.source_separation
                    else "未启用音源分离",
                )
                separation = separate_hpss(
                    pre.samples, pre.sample_rate, enabled=config.source_separation
                )
                if separation.warning:
                    warnings.append(separation.warning)
                pitch_signal = separation.harmonic
                if separation.used and separation.percussive is not None:
                    onset_signal = (
                        0.35 * separation.harmonic + separation.percussive
                    ).astype(np.float32)
                else:
                    onset_signal = pre.samples
                details.update(separation.summary())
                emit("separation", "可选音源分离", 0.10, "分解阶段完成")

            # 4. Backend / model preparation ---------------------------------
            current_stage = "model"
            with recorder.stage("model", "模型准备") as details:
                emit(
                    "model",
                    "模型准备",
                    0.10,
                    "准备高精度 ONNX 多音高模型"
                    if config.mode is RecognitionMode.HIGH_ACCURACY
                    else "快速模式：使用内置谐波 NMF，无需模型下载",
                )
                manager = self.model_manager
                if manager is None and config.mode is RecognitionMode.HIGH_ACCURACY:
                    manager = ModelManager(
                        config.model_directory(),
                        default_download_timeout_s=config.download_timeout_s,
                    )

                def _download_progress(item: DownloadProgress) -> None:
                    fraction = 0.10 + 0.025 * min(100.0, max(0.0, item.percent)) / 100.0
                    emit(
                        "model",
                        "下载模型",
                        fraction,
                        item.message,
                        {"download": item.to_dict()},
                    )

                backend = create_pitch_backend(
                    config,
                    manager,
                    download_progress=_download_progress
                    if config.mode is RecognitionMode.HIGH_ACCURACY
                    else None,
                )
                if config.mode is RecognitionMode.HIGH_ACCURACY and manager is not None:
                    status = manager.verify(BASIC_PITCH_ONNX.id)
                    details.update(
                        {
                            "model_id": BASIC_PITCH_ONNX.id,
                            "model_path": status.path,
                            "model_valid": status.valid,
                            "model_reason": status.reason,
                            "model_license": BASIC_PITCH_ONNX.license,
                            "model_version": BASIC_PITCH_ONNX.model_version,
                            "model_sha256": BASIC_PITCH_ONNX.sha256,
                        }
                    )
                else:
                    details.update({"backend": backend.name, "model_id": None})
                emit(
                    "model",
                    "模型准备",
                    0.13,
                    f"后端就绪：{backend.name}",
                )

            # 5. Polyphonic pitch analysis -----------------------------------
            current_stage = "pitch"
            analysis = None
            with recorder.stage("pitch", "多音高与音符活动检测") as details:
                emit(
                    "pitch",
                    "多音高分析",
                    0.13,
                    "开始帧级多音高分析（允许同时输出多个音高）",
                )

                def _pitch_progress(fraction: float, message: str) -> None:
                    emit(
                        "pitch",
                        "多音高分析",
                        0.13 + 0.35 * float(np.clip(fraction, 0.0, 1.0)),
                        message,
                    )

                analysis = backend.infer(
                    pitch_signal,
                    pre.sample_rate,
                    progress=_pitch_progress,
                    compute_harmonic_energy=True,
                )
                details.update(analysis.summary())
                for warning in analysis.metadata.get("warnings", []):
                    warnings.append(str(warning))
                emit(
                    "pitch",
                    "多音高分析",
                    0.48,
                    f"{analysis.backend}：{len(analysis.times)} 帧 × 88 音高",
                )

            # 6. Note event decoding ------------------------------------------
            current_stage = "note_decode"
            with recorder.stage("note_decode", "音符事件解码") as details:
                emit(
                    "note_decode",
                    "音符事件解码",
                    0.48,
                    "从多音高激活和 onset 激活解码音符（未量化）",
                )
                decoded = decode_from_analysis(
                    analysis, config, source=analysis.backend
                )
                analysis.notes = decoded
                details.update(
                    {
                        "decoded_notes": len(decoded),
                        "frame_threshold": config.frame_threshold,
                        "onset_threshold": config.onset_threshold,
                        "min_note_duration_s": config.min_note_duration_s,
                    }
                )
                emit(
                    "note_decode",
                    "音符事件解码",
                    0.53,
                    f"解码得到 {len(decoded)} 个候选音符",
                )

            # 7. Independent audio onset detection ---------------------------
            current_stage = "onset"
            with recorder.stage("onset", "独立起音检测") as details:
                emit("onset", "独立起音检测", 0.53, "计算对数谱通量并拾取起音")
                onsets = detect_onsets(
                    onset_signal,
                    pre.sample_rate,
                    hop_length=256,
                    n_fft=2048,
                )
                details.update(onsets.summary())
                emit(
                    "onset",
                    "独立起音检测",
                    0.61,
                    f"检测到 {len(onsets.onset_times)} 个起音",
                )

            # 8. Beat and tempo tracking -------------------------------------
            current_stage = "beat"
            beat_grid = None
            with recorder.stage("beat", "节拍与速度分析") as details:
                emit(
                    "beat",
                    "节拍与速度分析",
                    0.61,
                    "自动 DP 节拍跟踪（支持速度变化）"
                    if config.beat_mode.value == "auto"
                    else f"按手动 BPM {config.manual_bpm:g} 对齐相位",
                )
                combined_times, combined_env = combine_onset_envelopes(
                    # Rhythm must remain independent of pitch analysis.  The
                    # combination helper is available for experiments, but the
                    # production beat track uses only the audio flux envelope.
                    onsets, analysis, pitch_weight=0.0
                )
                emit("beat", "节拍与速度分析", 0.64, "估计局部速度并搜索拍点")
                try:
                    beat_grid = track_beats(
                        onsets,
                        pre.duration_s,
                        manual_bpm=config.manual_bpm
                        if config.beat_mode.value == "manual"
                        else None,
                        samples=pre.samples,
                        sample_rate=pre.sample_rate,
                        onset_for_tracking=combined_env,
                    )
                    details.update(
                        {
                            "bpm": beat_grid.bpm,
                            "beat_count": len(beat_grid.beat_times),
                            "steady": beat_grid.steady,
                            "source": beat_grid.source,
                            "confidence": beat_grid.confidence,
                            "downbeat_confidence": beat_grid.downbeat_confidence,
                            "beats_per_bar": beat_grid.beats_per_bar,
                            "tempo_map_points": len(beat_grid.tempo_map),
                        }
                    )
                    emit(
                        "beat",
                        "节拍与速度分析",
                        0.71,
                        f"节拍完成：约 {beat_grid.bpm:.1f} BPM"
                        f"{'（变速）' if not beat_grid.steady else ''}",
                    )
                    for warning in beat_grid.metadata.get("warnings", []):
                        warnings.append(str(warning))
                except BeatTrackingError as exc:
                    # Beat analysis is independent and must not discard valid
                    # polyphonic notes.  The failure is explicit and recorded.
                    warnings.append(f"节拍跟踪未完成，继续输出未量化音符: {exc}")
                    details["non_fatal_error"] = f"{type(exc).__name__}: {exc}"
                    emit(
                        "beat",
                        "节拍与速度分析",
                        0.71,
                        f"节拍跟踪失败，继续保留未量化音符：{exc}",
                    )

            # 9. Fusion: onset snapping, duplicates, overtones, limits --------
            current_stage = "fusion"
            with recorder.stage("fusion", "音符事件融合") as details:
                emit(
                    "fusion",
                    "音符事件融合",
                    0.71,
                    "起音对齐、同音合并、时长过滤、泛音证据核验",
                )
                fusion_trace_stages: list[dict[str, Any]] = []
                fusion = fuse_note_events(
                    decoded,
                    onsets,
                    config,
                    audio_duration_s=pre.duration_s,
                    fundamental_energy=analysis.fundamental_energy,
                    energy_times=analysis.times,
                    trace_stages=fusion_trace_stages,
                )
                fused_notes = fusion.notes
                details.update(fusion.diagnostics)
                emit(
                    "fusion",
                    "音符事件融合",
                    0.81,
                    f"融合后 {len(fused_notes)} 个音符；"
                    f"同音重复移除 {fusion.diagnostics['same_pitch_duplicates_removed']}，"
                    f"泛音移除 {fusion.diagnostics['overtone_candidates_removed']}",
                )

            # 10. Voice assignment ------------------------------------------
            current_stage = "voice"
            with recorder.stage("voice", "声部归属") as details:
                emit(
                    "voice",
                    "声部归属",
                    0.81,
                    "综合时间重叠、音高/运动连续性、音色特征分配声部",
                )
                timbre = compute_note_timbres(
                    pitch_signal, pre.sample_rate, fused_notes
                )
                voiced_notes, voice_diag = assign_voices(
                    fused_notes,
                    voice_count=config.voice_count if config.polyphonic else 1,
                    timbre=timbre,
                )
                candidate_trace_stages = list(fusion_trace_stages)
                candidate_trace_stages.append(
                    {
                        "stage": "voice_assignment_output",
                        "notes": list(voiced_notes),
                        "dropped": [],
                        "details": {
                            "input_note_count": len(fused_notes),
                            "output_note_count": len(voiced_notes),
                        },
                    }
                )
                details.update(voice_diag)
                details["timbre_feature"] = "median spectral centroid in first 180 ms"
                emit(
                    "voice",
                    "声部归属",
                    0.87,
                    f"分配 {voice_diag['voice_count']} 个声部；"
                    f"重叠冲突 {voice_diag['overlap_violations']}，"
                    f"归属歧义 {voice_diag['ambiguous_notes']}",
                )

            # 10b. Conservative misrecognition cleanup (separate copy only) --
            current_stage = "cleanup"
            with recorder.stage("cleanup", "误识别清理（独立清理版）") as details:
                emit(
                    "cleanup",
                    "误识别清理",
                    0.87,
                    f"清理强度：{config.cleanup_mode.value}（原始音符与 raw.mid 不改动）",
                )
                cleanup_result = cleanup_notes(
                    voiced_notes,
                    config=config,
                    mode=config.cleanup_mode,
                    fundamental_energy=analysis.fundamental_energy,
                    energy_times=analysis.times,
                    onset_analysis=onsets,
                    pitch_onset_activations=analysis.onset_activations,
                    pitch_times=analysis.times,
                )
                cleaned_notes = (
                    cleanup_result.notes if cleanup_result.report.applied else None
                )
                cleanup_report = cleanup_result.report
                # Keep read-only references to the same evidence grids so the
                # A/B view can re-evaluate off/light/medium on this exact
                # transcription without re-running recognition or changing
                # raw notes.  These arrays are not serialised to result.json.
                cleanup_evidence = {
                    "notes": list(voiced_notes),
                    "fundamental_energy": analysis.fundamental_energy,
                    "energy_times": analysis.times,
                    "onset_analysis": onsets,
                    "pitch_onset_activations": analysis.onset_activations,
                    # Read-only model evidence retained for offline miss diagnostics.
                    # It is in-memory only and is not serialised to result.json.
                    "pitch_note_activations": analysis.note_activations,
                    "pitch_times": analysis.times,
                    # Read-only, in-memory candidate provenance.  These snapshots
                    # are intentionally excluded from result.json.
                    "decoded_notes": list(decoded),
                    "candidate_trace_stages": candidate_trace_stages,
                    "raw_result_notes": list(voiced_notes),
                }
                details.update(
                    {
                        "mode": cleanup_report.mode,
                        "applied": cleanup_report.applied,
                        "before_count": cleanup_report.before_count,
                        "after_count": cleanup_report.after_count,
                        "removed_count": cleanup_report.removed_count,
                        "suspect_marked_count": cleanup_report.suspect_marked_count,
                        "removed_by_code": cleanup_report.removed_by_code,
                        "marked_by_code": cleanup_report.marked_by_code,
                        "thresholds": cleanup_report.thresholds,
                    }
                )
                emit(
                    "cleanup",
                    "误识别清理",
                    0.885,
                    (
                        f"清理前 {cleanup_report.before_count} → 清理后 "
                        f"{cleanup_report.after_count}，过滤 {cleanup_report.removed_count}，"
                        f"疑似标记保留 {cleanup_report.suspect_marked_count}"
                    ),
                )

            # 11. Optional quantization -------------------------------------
            current_stage = "quantization"
            with recorder.stage("quantization", "可选节奏网格量化") as details:
                emit(
                    "quantization",
                    "可选节奏网格量化",
                    0.89,
                    "量化关闭：仅输出原始时间"
                    if config.quantization.value == "off"
                    else f"按 {config.quantization.value} / {config.rhythm_grid.value} 生成副本",
                )
                quantized_obj = quantize_notes(
                    voiced_notes,
                    beat_grid,
                    config,
                    duration_s=pre.duration_s,
                )
                if quantized_obj is not None:
                    details.update(quantized_obj.report.to_dict())
                    if not quantized_obj.report.applied:
                        warnings.append(
                            f"未执行量化：{quantized_obj.report.reason}"
                        )
                else:
                    details.update({"applied": False, "reason": "配置关闭"})
                emit(
                    "quantization",
                    "可选节奏网格量化",
                    0.91,
                    "未量化"
                    if quantized_obj is None
                    else (
                        f"量化副本完成（网格 {quantized_obj.report.resolved_grid}，"
                        f"平均起始移动 {quantized_obj.report.mean_abs_start_shift_ms:.1f} ms）"
                        if quantized_obj.report.applied
                        else "量化未执行，保留原始时间"
                    ),
                )
            quant_report = quantized_obj.report if quantized_obj is not None else None
            quantized_notes = (
                quantized_obj.notes
                if quantized_obj is not None and quantized_obj.report.applied
                else None
            )

            # 12. Export raw/cleaned/quantized MIDI + sidecars --------------
            current_stage = "export"
            raw_export = None
            cleaned_export = None
            quant_export = None
            cleanup_report_path = None
            with recorder.stage("export", "MIDI 与结果导出") as details:
                emit(
                    "export",
                    "MIDI 与结果导出",
                    0.91,
                    "写出未量化原始 MIDI、音符 JSON/CSV 与节拍 CSV",
                )
                raw_json = out / "notes_raw.json"
                raw_csv = out / "notes_raw.csv"
                raw_midi = out / "raw.mid"
                write_json(
                    raw_json,
                    [
                        {
                            **note.to_dict(),
                            "duration": round(note.duration, 6),
                        }
                        for note in voiced_notes
                    ],
                )
                write_notes_csv(raw_csv, voiced_notes)
                raw_export = export_midi(
                    raw_midi,
                    voiced_notes,
                    beat_grid,
                    quantized=False,
                )
                files.update(
                    {
                        "notes_raw_json": str(raw_json),
                        "notes_raw_csv": str(raw_csv),
                        "raw_midi": str(raw_midi),
                    }
                )
                if beat_grid is not None and len(beat_grid.beat_times):
                    beats_csv = out / "beats.csv"
                    atomic_write_text(beats_csv, _beat_csv_text(beat_grid))
                    files["beats_csv"] = str(beats_csv)
                if cleaned_notes is not None and cleanup_report.applied:
                    cleaned_json = out / "notes_cleaned.json"
                    cleaned_csv = out / "notes_cleaned.csv"
                    cleaned_midi = out / "cleaned.mid"
                    cleanup_report_path = out / "cleanup_report.json"
                    write_json(
                        cleaned_json,
                        [
                            {
                                **note.to_dict(),
                                "duration": round(note.duration, 6),
                            }
                            for note in cleaned_notes
                        ],
                    )
                    write_notes_csv(cleaned_csv, cleaned_notes)
                    write_json(cleanup_report_path, cleanup_report.to_dict())
                    cleaned_export = export_midi(
                        cleaned_midi,
                        cleaned_notes,
                        beat_grid,
                        quantized=False,
                        marker="cleaned_unquantized",
                    )
                    files.update(
                        {
                            "notes_cleaned_json": str(cleaned_json),
                            "notes_cleaned_csv": str(cleaned_csv),
                            "cleanup_report_json": str(cleanup_report_path),
                            "cleaned_midi": str(cleaned_midi),
                        }
                    )
                if quantized_notes is not None and quant_report is not None:
                    quant_json = out / "notes_quantized.json"
                    quant_csv = out / "notes_quantized.csv"
                    quant_midi = out / "quantized.mid"
                    quant_payload = []
                    for index, note in enumerate(quantized_notes):
                        raw_note = voiced_notes[index] if index < len(voiced_notes) else None
                        extra = (
                            {
                                "raw_start": round(raw_note.start, 6),
                                "raw_end": round(raw_note.end, 6),
                                "raw_duration": round(raw_note.duration, 6),
                            }
                            if raw_note is not None
                            else None
                        )
                        quant_payload.append(note.to_dict(extra=extra))
                    write_json(quant_json, quant_payload)
                    write_notes_csv(quant_csv, quantized_notes)
                    quant_export = export_midi(
                        quant_midi,
                        quantized_notes,
                        beat_grid,
                        quantized=True,
                    )
                    files.update(
                        {
                            "notes_quantized_json": str(quant_json),
                            "notes_quantized_csv": str(quant_csv),
                            "quantized_midi": str(quant_midi),
                        }
                    )
                details.update(
                    {
                        "raw_midi": raw_export.to_dict(),
                        "cleaned_midi": (
                            cleaned_export.to_dict() if cleaned_export else None
                        ),
                        "cleanup_report": (
                            str(cleanup_report_path) if cleanup_report_path else None
                        ),
                        "quantized_midi": quant_export.to_dict() if quant_export else None,
                    }
                )
                emit(
                    "export",
                    "MIDI 与结果导出",
                    0.96,
                    f"原始 MIDI {raw_export.track_count} 轨 / {raw_export.note_count} 音符"
                    + (
                        f" + 清理版 MIDI {cleaned_export.note_count} 音符"
                        if cleaned_export
                        else ""
                    )
                    + (" + 量化 MIDI" if quant_export else ""),
                )

            # 13. Read-back MIDI validation --------------------------------
            current_stage = "midi_validation"
            validations = []
            with recorder.stage("midi_validation", "MIDI 回读验证") as details:
                emit(
                    "midi_validation",
                    "MIDI 回读验证",
                    0.96,
                    "重新读取 MIDI，检查 note_on/off 配对、轨道和时间",
                )
                raw_report = validate_midi(
                    raw_export.path,
                    voiced_notes,
                    expected_channel_by_voice=raw_export.channel_by_voice,
                )
                validations.append(raw_report)
                if not raw_report.valid:
                    raise MidiValidationError(
                        "原始 MIDI 回读验证失败: " + "; ".join(raw_report.errors)
                    )
                if cleaned_export is not None and cleaned_notes is not None:
                    cleaned_report_valid = validate_midi(
                        cleaned_export.path,
                        cleaned_notes,
                        expected_channel_by_voice=cleaned_export.channel_by_voice,
                    )
                    validations.append(cleaned_report_valid)
                    if not cleaned_report_valid.valid:
                        raise MidiValidationError(
                            "清理版 MIDI 回读验证失败: "
                            + "; ".join(cleaned_report_valid.errors)
                        )
                if quant_export is not None and quantized_notes is not None:
                    quant_report_valid = validate_midi(
                        quant_export.path,
                        quantized_notes,
                        expected_channel_by_voice=quant_export.channel_by_voice,
                    )
                    validations.append(quant_report_valid)
                    if not quant_report_valid.valid:
                        raise MidiValidationError(
                            "量化 MIDI 回读验证失败: "
                            + "; ".join(quant_report_valid.errors)
                        )
                details["reports"] = [report.to_dict() for report in validations]
                emit(
                    "midi_validation",
                    "MIDI 回读验证",
                    0.995,
                    f"验证通过：{sum(report.note_count for report in validations)} 个回读音符",
                )

            # 14. Diagnostics and manifest ---------------------------------
            current_stage = "finalize"
            elapsed = time.perf_counter() - started
            diagnostics: dict[str, Any] = {
                "engine": "transcription_engine",
                "engine_version": __version__,
                "created_at": utc_now_iso(),
                "input": {
                    "path": str(input_path),
                    "duration_s": audio.duration_s,
                    "sample_rate": audio.sample_rate,
                    "original_sample_rate": audio.original_sample_rate,
                    "channels_original": audio.original_channels,
                    "format": audio.source_format,
                    "metadata": audio.metadata,
                },
                "config": config.to_dict(),
                "preprocessing": {
                    "peak_before": pre.peak_before,
                    "peak_after": pre.peak_after,
                    "dc_offset": pre.dc_offset,
                    "highpass_hz": pre.highpass_hz,
                    "warnings": list(pre.warnings),
                },
                "separation": separation.summary(),
                "pitch": analysis.summary(),
                "onsets": onsets.summary(),
                "beats": beat_grid.to_dict() if beat_grid is not None else None,
                "fusion": fusion.diagnostics,
                "voice_assignment": voice_diag,
                "cleanup": cleanup_report.to_dict(),
                "quantization": quant_report.to_dict() if quant_report else None,
                "exports": [
                    raw_export.to_dict(),
                    *([cleaned_export.to_dict()] if cleaned_export else []),
                    *([quant_export.to_dict()] if quant_export else []),
                ],
                "validation": [report.to_dict() for report in validations],
                "warnings": warnings,
                "hardware_start": hardware_start,
                "hardware_end": hardware_snapshot(),
                "stage_timings": [stage.to_dict() for stage in stages],
                "elapsed_s": round(elapsed, 4),
            }
            diag_path = out / "diagnostics.json"
            write_json(diag_path, diagnostics)
            files["diagnostics_json"] = str(diag_path)
            from .models import TranscriptionResult

            result = TranscriptionResult(
                input_path=str(input_path),
                output_dir=str(out),
                config=config.to_dict(),
                notes=voiced_notes,
                quantized_notes=quantized_notes,
                beat_grid=beat_grid,
                onset_analysis=onsets,
                pitch_backend=analysis.backend,
                files=files,
                validation=validations,
                quantization=quant_report,
                stages=list(stages),
                diagnostics=diagnostics,
                cleaned_notes=cleaned_notes,
                cleanup=cleanup_report,
                cleanup_evidence=cleanup_evidence,
            )
            result_path = out / "result.json"
            files["result_json"] = str(result_path)
            write_json(result_path, result.to_dict())
            # Add diagnostics to stage list only after the result exists.
            emit("complete", "完成", 1.0, f"全部完成，用时 {elapsed:.2f}s")
            return result
        except StageExecutionError:
            raise
        except Exception as exc:
            raise StageExecutionError(current_stage, exc) from exc


def run_pipeline(
    audio_path: str | Path,
    *,
    config: TranscriptionConfig | None = None,
    output_dir: str | Path | None = None,
    progress: ProgressCallback | None = None,
    model_manager: ModelManager | None = None,
):
    """Convenience entry point used by the CLI and Streamlit UI."""
    return TranscriptionEngine(config, model_manager=model_manager).transcribe(
        audio_path, output_dir=output_dir, progress=progress
    )
