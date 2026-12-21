"""Streamlit page for the independent multi-voice transcription engine.

The legacy MuScriptor page remains in ``app.py``; this module is imported only
by the new-engine tab and has no dependency on legacy transcription code.
"""

from __future__ import annotations

import os
import re
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from transcription_engine import (
    BeatMode,
    CleanupMode,
    QuantizationMode,
    RecognitionMode,
    RhythmGrid,
    TranscriptionConfig,
)
from transcription_engine.errors import StageExecutionError, TranscriptionEngineError
from transcription_engine.model_manager import BASIC_PITCH_ONNX, ModelManager
from transcription_engine.pipeline import run_pipeline
from transcription_engine.ab_compare import generate_cleanup_ab

_MODEL_LABELS = {
    "高精度（Basic Pitch ONNX）": RecognitionMode.HIGH_ACCURACY,
    "快速（内置谐波 NMF）": RecognitionMode.FAST,
}
_QUANT_LABELS = {
    "关闭": QuantizationMode.OFF,
    "轻度": QuantizationMode.LIGHT,
    "中度": QuantizationMode.MEDIUM,
    "强度": QuantizationMode.STRONG,
}
_GRID_LABELS = {
    "自动": RhythmGrid.AUTO,
    "1/4": RhythmGrid.QUARTER,
    "1/8": RhythmGrid.EIGHTH,
    "1/16": RhythmGrid.SIXTEENTH,
    "三连音": RhythmGrid.TRIPLET,
}
_CLEANUP_LABELS = {
    "关闭": CleanupMode.OFF,
    "轻度": CleanupMode.LIGHT,
    "中度": CleanupMode.MEDIUM,
}
_DEVICE_LABELS = {
    "自动（优先 CUDA，不可用/不足时回退 CPU）": "auto",
    "仅 CPU": "cpu",
    "优先 CUDA": "cuda",
}


def _safe_stem(value: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return stem[:50] or "audio"


def _zip_results(task_dir: Path, result_files: dict[str, str] | None = None) -> Path:
    zip_path = task_dir / "engine_results.zip"
    if result_files:
        paths = [Path(value) for value in result_files.values()]
        paths = [path for path in paths if path.is_file()]
    else:
        paths = [path for path in sorted(task_dir.rglob("*")) if path.is_file()]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(paths)):
            if path.is_file() and path.resolve() != zip_path.resolve():
                try:
                    arcname = path.resolve().relative_to(task_dir.resolve())
                except ValueError:
                    arcname = Path(path.name)
                archive.write(path, arcname)
    return zip_path


def _render_result(result, task_dir: Path) -> None:
    cols = st.columns(4)
    cols[0].metric("音符（原始）", len(result.notes))
    cols[1].metric("声部", len({note.voice for note in result.notes}))
    cols[2].metric(
        "BPM",
        f"{result.beat_grid.bpm:.1f}" if result.beat_grid is not None else "未检测",
    )
    elapsed = result.diagnostics.get("elapsed_s", result.stages[-1].duration_s if result.stages else 0)
    cols[3].metric("耗时", f"{elapsed:.2f} s")

    cleanup = getattr(result, "cleanup", None)
    if cleanup is not None:
        if cleanup.applied:
            st.caption(
                f"误识别清理（{cleanup.mode}）：清理前 {cleanup.before_count} → "
                f"清理后 {cleanup.after_count} 个音符；过滤 {cleanup.removed_count}，"
                f"疑似标记保留 {cleanup.suspect_marked_count}。"
                "原始音符与原始 MIDI 未被修改，清理版单独导出。"
            )
            if cleanup.filtered_notes:
                with st.expander(
                    f"被过滤音符明细（{len(cleanup.filtered_notes)}）", expanded=True
                ):
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "pitch": item["pitch"],
                                    "start_s": round(item["start"], 4),
                                    "end_s": round(item["end"], 4),
                                    "confidence": round(item["confidence"], 3),
                                    "voice": item["voice"],
                                    "codes": " | ".join(item.get("codes", [])),
                                    "reason": item["reason"],
                                }
                                for item in cleanup.filtered_notes
                            ]
                        ),
                        hide_index=True,
                        height=220,
                    )
            if cleanup.marked_notes:
                with st.expander(
                    f"疑似但保留的音符（{len(cleanup.marked_notes)}，仅诊断标记）"
                ):
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "pitch": item["pitch"],
                                    "start_s": round(item["start"], 4),
                                    "end_s": round(item["end"], 4),
                                    "confidence": round(item["confidence"], 3),
                                    "voice": item["voice"],
                                    "codes": " | ".join(item.get("codes", [])),
                                    "reason": item["reason"],
                                }
                                for item in cleanup.marked_notes
                            ]
                        ),
                        hide_index=True,
                        height=220,
                    )
        else:
            st.caption(
                f"误识别清理：关闭（清理前 {cleanup.before_count} → "
                f"清理后 {cleanup.after_count} 个音符）"
            )

    _render_cleanup_ab(result)

    if result.beat_grid is not None:
        label = "固定速度" if result.beat_grid.steady else "检测到速度变化（写入 Tempo Map）"
        st.caption(
            f"节拍：{result.beat_grid.bpm:.1f} BPM · {len(result.beat_grid.beat_times)} 拍 · {label}"
            f" · 重拍置信度 {result.beat_grid.downbeat_confidence:.2f}"
        )
    else:
        st.warning("节拍/速度分析未成功；已继续输出未量化音符，未猜测量化网格。")

    if result.quantization is not None:
        q = result.quantization
        if q.applied:
            st.caption(
                f"量化副本：{q.resolved_grid} / 每拍 {q.subdivisions_per_beat} 格 · "
                f"力度 {q.strength:.2f} · 起始平均移动 {q.mean_abs_start_shift_ms:.1f} ms · "
                f"原始时间仍单独保留于未量化 MIDI。"
            )
        else:
            st.warning(f"未生成量化 MIDI：{q.reason}")

    if result.notes:
        frame = pd.DataFrame(
            [
                {
                    "pitch": note.pitch,
                    "start_s": round(note.start, 4),
                    "end_s": round(note.end, 4),
                    "velocity": note.velocity,
                    "voice": note.voice,
                    "confidence": round(note.confidence, 3),
                    "flags": " | ".join(note.flags),
                }
                for note in result.notes
            ]
        )
        st.dataframe(frame, hide_index=True, height=250)
    else:
        st.warning("没有识别出音符；可尝试降低音高置信度阈值或检查音频。")

    for validation in result.validation:
        name = Path(validation.path).name
        if "quantized" in name:
            kind = "量化 MIDI"
        elif "cleaned" in name:
            kind = "清理版 MIDI"
        else:
            kind = "原始 MIDI"
        if validation.valid:
            st.success(
                f"{kind} 回读验证通过：{validation.note_count} 个音符、{validation.track_count} 个轨道"
            )
        else:
            st.error(f"{kind} 回读验证失败：" + "; ".join(validation.errors))
    for warning in result.diagnostics.get("warnings", []):
        st.warning(warning)

    buttons = [
        ("下载原始（未清理、未量化）MIDI", "raw_midi", "audio/midi", "raw.mid"),
        ("下载清理版（未量化）MIDI", "cleaned_midi", "audio/midi", "cleaned.mid"),
        ("下载量化 MIDI", "quantized_midi", "audio/midi", "quantized.mid"),
        ("下载清理报告 JSON", "cleanup_report_json", "application/json", "cleanup_report.json"),
        ("下载清理后音符 CSV", "notes_cleaned_csv", "text/csv", "notes_cleaned.csv"),
        ("下载结果 JSON", "result_json", "application/json", "result.json"),
        ("下载原始音符 CSV", "notes_raw_csv", "text/csv", "notes_raw.csv"),
        ("下载诊断 JSON", "diagnostics_json", "application/json", "diagnostics.json"),
    ]
    columns = st.columns(3)
    column_index = 0
    for label, key, mime, filename in buttons:
        path_value = result.files.get(key)
        if not path_value or not Path(path_value).is_file():
            continue
        columns[column_index % 3].download_button(
            label,
            Path(path_value).read_bytes(),
            file_name=filename,
            mime=mime,
            key=f"new_engine_download_{filename}_{task_dir.name}",
        )
        column_index += 1
    # Build this after the A/B panel has run so "all results" includes the
    # independent ab/ directory (variant MIDIs, renders, clips and report).
    zip_files = dict(result.files)
    ab_dir = Path(result.output_dir) / "ab"
    if ab_dir.is_dir():
        for index, path in enumerate(sorted(ab_dir.rglob("*"))):
            if path.is_file():
                zip_files[f"ab_{index}"] = str(path)
    zip_path = _zip_results(task_dir, zip_files)
    st.download_button(
        "下载全部结果 ZIP",
        zip_path.read_bytes(),
        file_name=zip_path.name,
        mime="application/zip",
        key=f"new_engine_download_zip_{task_dir.name}",
        type="primary",
    )
    st.caption(f"输出目录：{task_dir}")
    with st.expander("配置、阶段耗时与后端信息"):
        st.json(
            {
                "config": result.config,
                "pitch_backend": result.pitch_backend,
                "stage_timings": [
                    {"stage": stage.stage, "duration_s": round(stage.duration_s, 3)}
                    for stage in result.stages
                ],
                "fusion": result.diagnostics.get("fusion"),
                "voice_assignment": result.diagnostics.get("voice_assignment"),
                "model": result.diagnostics.get("pitch", {}).get("providers"),
                "warnings": result.diagnostics.get("warnings", []),
            }
        )
    st.caption(
        "说明：Basic Pitch 官方建议单乐器混音；对商业歌曲、密集多乐器混音和声部归属，"
        "结果只是推断。请用未量化 MIDI 对照原音频复核。"
    )


def _render_cleanup_ab(result) -> None:
    """Show non-destructive raw/off, light and medium comparison for this run."""

    evidence = getattr(result, "cleanup_evidence", None)
    if not evidence:
        return
    st.markdown("#### 清理结果 A/B 验证（原始 / light / medium）")
    cache_key = (
        f"cleanup_ab_bundle::{result.output_dir}::"
        f"{result.diagnostics.get('created_at', '')}"
    )
    bundle = st.session_state.get(cache_key)
    if bundle is None:
        try:
            bundle = generate_cleanup_ab(
                result,
                output_dir=Path(result.output_dir) / "ab",
                source_audio_path=result.input_path,
                render_audio=True,
                extract_clips=True,
                overwrite=True,
            )
            st.session_state[cache_key] = bundle
        except Exception as exc:
            st.warning(f"清理 A/B 对照生成失败：{type(exc).__name__}: {exc}")
            return
    report = bundle["report"]
    rows = []
    for mode in ("off", "light", "medium"):
        item = report["modes"][mode]
        stats = item["stats"]
        pitch_range = stats["pitch_range"]
        duration = stats["duration_s"]
        rows.append(
            {
                "模式": item["label"],
                "音符数": stats["note_count"],
                "声部数": stats["voice_count"],
                "音域": (
                    f"{pitch_range['min_name']}–{pitch_range['max_name']} "
                    f"(MIDI {pitch_range['min']}–{pitch_range['max']})"
                    if pitch_range["min"] is not None
                    else "—"
                ),
                "时长最小 (s)": duration["min"] if duration["min"] is not None else "—",
                "时长中位 (s)": duration["median"] if duration["median"] is not None else "—",
                "时长最大 (s)": duration["max"] if duration["max"] is not None else "—",
                "时长 P10 / P90 (s)": (
                    f"{duration['p10']} / {duration['p90']}"
                    if duration["p10"] is not None
                    else "—"
                ),
                "过滤": item["removed_count"],
                "疑似标记保留": item["suspect_marked_count"],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "A/B 三份试听由 raw_off.mid / cleaned_light.mid / cleaned_medium.mid 读取，"
        "使用同一确定性钢琴音色渲染，仅用于对照听辨；不会修改或覆盖原始 MIDI。"
        "被过滤音符的局部试听直接截取自上传播入的原始音频。"
    )
    columns = st.columns(3)
    for index, mode in enumerate(("off", "light", "medium")):
        rendered = bundle.get("rendered", {}).get(mode)
        if rendered and Path(rendered["path"]).is_file():
            with columns[index]:
                st.caption(f"{report['modes'][mode]['label']} · 渲染试听")
                st.audio(Path(rendered["path"]).read_bytes(), format="audio/wav")
    for mode in ("light", "medium"):
        item = report["modes"][mode]
        filtered = item["filtered_notes"]
        with st.expander(
            f"{item['label']} 被过滤音符时间/音高/原因与局部音频（{len(filtered)}）",
            expanded=bool(filtered),
        ):
            if not filtered:
                st.caption("该模式没有过滤音符。")
                continue
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "pitch": row["pitch"],
                            "note": row["pitch_name"],
                            "start_s": round(row["start"], 4),
                            "end_s": round(row["end"], 4),
                            "voice": row["voice"],
                            "confidence": round(row["confidence"], 3),
                            "codes": " | ".join(row.get("codes", [])),
                            "reason": row["reason"],
                        }
                        for row in filtered
                    ]
                ),
                hide_index=True,
                height=min(320, 70 + 35 * len(filtered)),
            )
            for row in filtered:
                clip = row.get("audition_clip")
                if not clip:
                    continue
                clip_path = Path(bundle["output_dir"]) / clip["file"]
                if clip_path.is_file():
                    st.caption(
                        f"{row['pitch_name']} (MIDI {row['pitch']}) · "
                        f"{row['start']:.3f}–{row['end']:.3f}s · 局部源音频 "
                        f"{clip['clip_start_s']:.3f}–{clip['clip_end_s']:.3f}s"
                    )
                    st.audio(clip_path.read_bytes(), format="audio/wav")
    report_path = Path(bundle["report_path"])
    if report_path.is_file():
        st.download_button(
            "下载清理 A/B 对照报告 JSON",
            report_path.read_bytes(),
            file_name="ab_report.json",
            mime="application/json",
            key=f"new_engine_ab_download_{Path(result.output_dir).name}",
        )
    st.caption(
        f"A/B 产物目录：{bundle['output_dir']}（raw_off.mid / cleaned_light.mid / "
        "cleaned_medium.mid 与 rendered/、clips/、ab_report.json）"
    )


def render_new_engine_tab(base_dir: Path, out_dir: Path) -> None:
    st.header("新版独立多声部引擎")
    st.write(
        "独立流水线：音频预处理 → 多音高/活动检测 → 独立起音与节拍 → 音符融合 → "
        "声部归属 → 原始/可选量化 MIDI → 回读验证。"
    )
    st.caption(
        "默认输出未量化原始时间。量化是显式可选项，不会覆盖原始 MIDI。"
        "快速模式是内置 CQT+谐波 KL-NMF，高精度模式使用多音高 Basic Pitch ONNX。"
    )

    model_root = Path(
        st.session_state.get("new_engine_model_dir", "")
        or os.environ.get("TRANSCRIPTION_MODEL_DIR", "")
        or (base_dir / "models")
    )
    try:
        cache_status = ModelManager(model_root).verify(BASIC_PITCH_ONNX.id)
        if cache_status.valid:
            st.caption(f"模型缓存：已校验 · {cache_status.path}")
        else:
            st.caption(
                f"模型缓存：{cache_status.reason}。首次使用高精度模式会自动下载 "
                f"{BASIC_PITCH_ONNX.size_bytes:,} 字节 ONNX 权重（断点续传、SHA256、总超时）。"
            )
    except Exception as exc:
        st.caption(f"模型缓存状态不可用：{type(exc).__name__}: {exc}")

    uploaded = st.file_uploader(
        "上传音频（新版引擎）",
        type=["wav", "mp3", "flac", "m4a", "ogg"],
        key="new_engine_audio",
    )
    if uploaded:
        st.audio(uploaded)
        st.caption(f"{uploaded.name} · {uploaded.size / 1024 / 1024:.1f} MB")

    left, right = st.columns(2)
    with left:
        mode_label = st.radio(
            "识别模式",
            list(_MODEL_LABELS),
            index=0,
            key="new_engine_mode",
            horizontal=True,
        )
        polyphonic = st.toggle(
            "多声部识别",
            value=True,
            key="new_engine_polyphonic",
            help="关闭后按最高声部/置信度保留单线条，仅用于明确的单音需求。",
        )
        separation = st.toggle(
            "音源分离（HPSS 谐波/瞬态分解）",
            value=False,
            key="new_engine_separation",
            help="这是谐波/打击乐分解，不是 Demucs 等乐器分轨；不能保证消除干扰，可能损失瞬态。",
        )
        beat_label = st.radio(
            "节拍检测",
            ["自动", "手动"],
            index=0,
            key="new_engine_beat_mode",
            horizontal=True,
        )
        bpm = st.number_input(
            "BPM（手动模式生效）",
            min_value=20.0,
            max_value=400.0,
            value=120.0,
            step=1.0,
            disabled=beat_label == "自动",
            key="new_engine_bpm",
        )
    with right:
        quant_label = st.selectbox(
            "量化",
            list(_QUANT_LABELS),
            index=0,
            key="new_engine_quantize",
            help="量化只写入另一个 MIDI 副本，原始 MIDI 始终保留。",
        )
        grid_label = st.selectbox(
            "节奏网格",
            list(_GRID_LABELS),
            index=0,
            disabled=quant_label == "关闭",
            key="new_engine_grid",
        )
        cleanup_label = st.selectbox(
            "误识别清理强度",
            list(_CLEANUP_LABELS),
            index=1,
            key="new_engine_cleanup",
            help=(
                "关闭/轻度/中度，默认轻度。只生成独立的清理版 MIDI 与报告，"
                "不修改原始 MIDI 与节奏；疑似但证据不足的音符只标记不删除。"
            ),
        )
        threshold = st.slider(
            "音高置信度阈值",
            min_value=0.20,
            max_value=0.95,
            value=0.50,
            step=0.01,
            key="new_engine_threshold",
            help="快速 CQT+KL-NMF 模式通常需要更低阈值（约 0.20–0.30）才能恢复更多和弦音。",
        )
        if _MODEL_LABELS[mode_label] is RecognitionMode.FAST and threshold > 0.35:
            st.warning(
                "快速 CQT+KL-NMF 在阈值高于约 0.35 时会明显漏掉和弦中的弱音；"
                "建议 0.20–0.30，或改用高精度模式。"
            )
        min_duration_ms = st.slider(
            "最小音符时长（毫秒）",
            min_value=20,
            max_value=500,
            value=50,
            step=5,
            key="new_engine_min_duration",
        )
        voice_mode = st.radio(
            "声部数量",
            ["自动", "手动"],
            index=0,
            horizontal=True,
            key="new_engine_voice_mode",
        )
        voice_count = st.number_input(
            "声部数量（手动模式生效）",
            min_value=1,
            max_value=8,
            value=2,
            step=1,
            disabled=voice_mode == "自动",
            key="new_engine_voice_count",
        )

    with st.expander("高级设置：设备与模型缓存"):
        device_label = st.selectbox(
            "推理设备",
            list(_DEVICE_LABELS),
            index=0,
            key="new_engine_device",
            help="当前安装的是 ONNX Runtime CPU 包时，选择 CUDA 会给出警告并回退 CPU。",
        )
        model_dir_value = st.text_input(
            "模型缓存目录（留空使用项目 models/，也可用 TRANSCRIPTION_MODEL_DIR）",
            key="new_engine_model_dir",
            placeholder=str(base_dir / "models"),
        )
    st.caption(
        "真实时间不被强制吸附到固定 BPM：只有选择量化时才生成量化副本；"
        "自动节拍允许速度变化，变速信息写入 Tempo Map。"
    )

    if st.button(
        "开始新版独立引擎扒谱",
        type="primary",
        disabled=uploaded is None,
        key="new_engine_start",
    ):
        task = out_dir / f"{datetime.now():%Y%m%d_%H%M%S}_new_{_safe_stem(Path(uploaded.name).stem)}"
        task.mkdir(parents=True, exist_ok=True)
        input_path = task / f"input{Path(uploaded.name).suffix.lower() or '.wav'}"
        input_path.write_bytes(uploaded.getvalue())
        try:
            config = TranscriptionConfig(
                mode=_MODEL_LABELS[mode_label],
                polyphonic=bool(polyphonic),
                source_separation=bool(separation),
                beat_mode=BeatMode.MANUAL if beat_label == "手动" else BeatMode.AUTO,
                manual_bpm=float(bpm) if beat_label == "手动" else None,
                quantization=_QUANT_LABELS[quant_label],
                rhythm_grid=_GRID_LABELS[grid_label],
                cleanup_mode=_CLEANUP_LABELS[cleanup_label],
                pitch_confidence_threshold=float(threshold),
                min_note_duration_s=float(min_duration_ms) / 1000.0,
                voice_count=int(voice_count) if voice_mode == "手动" else None,
                device=_DEVICE_LABELS[device_label],
                model_dir=model_dir_value.strip() or None,
            )
        except Exception as exc:
            st.error(f"配置无效：{exc}")
            st.stop()

        status = st.status("准备新版独立引擎……", expanded=True)
        progress_bar = st.progress(0, text="等待开始")
        download_slot = st.empty()
        stage_line = st.empty()
        log_box = st.empty()
        logs: list[str] = []

        def on_progress(event) -> None:
            progress_bar.progress(
                int(round(event.fraction * 100)),
                text=f"{event.label} · {event.message}",
            )
            status.update(label=f"{event.label} · {event.fraction * 100:.0f}%")
            stage_line.caption(
                f"阶段 `{event.stage}` · 已用 {event.elapsed_s:.1f}s · {event.message}"
            )
            logs.append(
                f"[{event.elapsed_s:7.1f}s] {event.label}: {event.message}"
            )
            log_box.code("\n".join(logs[-8:]), language="text")
            download = event.extra.get("download") if event.extra else None
            if download:
                percent = float(download.get("percent", 0.0))
                downloaded = int(download.get("bytes_downloaded", 0))
                total = max(1, int(download.get("total_bytes", 1)))
                speed = float(download.get("speed_bps", 0.0)) / 1024.0
                download_slot.progress(
                    max(0, min(100, int(percent))),
                    text=(
                        f"模型下载 {percent:.1f}% · {downloaded / 1024:.1f} / "
                        f"{total / 1024:.1f} KiB · {speed:.0f} KiB/s"
                    ),
                )
            elif event.stage == "model":
                download_slot.empty()

        try:
            result = run_pipeline(
                input_path,
                config=config,
                output_dir=task / "score",
                progress=on_progress,
            )
            download_slot.empty()
            stage_line.empty()
            status.update(label="新版独立引擎扒谱完成", state="complete", expanded=False)
            progress_bar.progress(100, text="完成")
            st.session_state["new_engine_last_result"] = result
            st.session_state["new_engine_last_task"] = str(task)
            st.success(f"完成。任务目录：{task}")
        except StageExecutionError as exc:
            status.update(label=f"失败于阶段 {exc.stage}", state="error")
            st.error(str(exc))
            if exc.__cause__ is not None:
                st.caption(f"底层异常：{type(exc.__cause__).__name__}: {exc.__cause__}")
            with st.expander("异常详情"):
                st.exception(exc)
            st.stop()
        except TranscriptionEngineError as exc:
            status.update(label="扒谱失败", state="error")
            st.error(str(exc))
            with st.expander("异常详情"):
                st.exception(exc)
            st.stop()
        except Exception as exc:
            status.update(label="未预期异常", state="error")
            st.error(f"{type(exc).__name__}: {exc}")
            with st.expander("异常详情"):
                st.exception(exc)
            st.stop()

    previous = st.session_state.get("new_engine_last_result")
    if previous is not None:
        st.divider()
        st.subheader("上次新版引擎结果")
        task_text = st.session_state.get("new_engine_last_task")
        if task_text:
            _render_result(previous, Path(task_text))
        else:
            st.caption("缺少任务目录信息；请重新运行。")
