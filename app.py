from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import streamlit as st

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)


def add_winget_links_to_path():
    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        links = Path(local) / "Microsoft" / "WinGet" / "Links"
        if links.exists():
            os.environ["PATH"] = str(links) + os.pathsep + os.environ.get("PATH", "")


def find_uvx():
    add_winget_links_to_path()
    found = shutil.which("uvx") or shutil.which("uvx.exe")
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(local) / "Microsoft" / "WinGet" / "Links" / "uvx.exe",
        Path(local) / "Programs" / "uv" / "uvx.exe",
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def run_beat_this_preflight():
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    command = [os.sys.executable, str(BASE / "ensure_beat_this.py")]
    result = subprocess.run(
        command, cwd=str(BASE), env=env, capture_output=True,
        text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode != 0:
        raise RuntimeError((result.stdout or "") + "\n" + (result.stderr or ""))
    return result.stdout


def run_muscriptor(audio_path: Path, output_path: Path, model_size: str):
    uvx = find_uvx()
    if not uvx:
        raise RuntimeError("找不到 uvx。请检查 uv 安装及 PATH。")
    preflight_log = run_beat_this_preflight()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    command = [
        uvx, "--torch-backend=cu128", "muscriptor", "transcribe",
        str(audio_path), "--model", model_size, "--output", str(output_path)
    ]
    result = subprocess.run(
        command, cwd=str(BASE), env=env, capture_output=True,
        text=True, encoding="utf-8", errors="replace"
    )
    log = preflight_log + "\n" + (result.stdout or "") + "\n" + (result.stderr or "")
    if result.returncode != 0:
        raise RuntimeError(f"MuScriptor 退出码 {result.returncode}\n{log}")
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"MuScriptor 返回成功，但没有生成 MIDI 文件。\n{log}")
    return log


def save_result_bundle(task: Path, files: list[Path]) -> Path:
    zip_path = task / "transcription_results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            if path.is_file():
                archive.write(path, path.relative_to(task))
    return zip_path


st.set_page_config(page_title="Music Transcriber", page_icon="🎼", layout="wide")
st.title("🎼 Music Transcriber v1.2.1")
st.caption("本地优先 · 自动扒谱 · MIDI 质量检测 · 吉他六线谱")

with st.sidebar:
    st.header("识别设置")
    model_size = st.selectbox(
        "MuScriptor 模型", ["small", "medium", "large"], index=1,
        help="RTX 3060 Laptop 6GB 建议 small 或 medium；large 显存风险较高。"
    )
    if model_size == "large":
        st.warning("large 对显存要求较高。RTX 3060 Laptop 6GB 很可能 CUDA OOM，不建议选择。")
        allow_large = st.checkbox("我已确认仍要尝试 large", value=False)
    else:
        allow_large = True
    make_sheets = st.checkbox(
        "生成五线谱文件（需要另外安装 MuseScore 4）", value=False,
        help="未安装 MuseScore 4 时请保持关闭；关闭后仍会输出 MIDI。"
    )
    st.caption(f"HF_ENDPOINT：{os.environ.get('HF_ENDPOINT', 'huggingface.co 默认端点')}")
    st.info("建议先用 30～60 秒片段测试，成功后再处理完整曲目。")

tab_transcribe, tab_quality, tab_guitar = st.tabs([
    "🎧 音频转 MIDI",
    "🔍 MIDI 自动质量检测",
    "🎸 MIDI 转吉他六线谱"
])

with tab_transcribe:
    st.header("音频转 MIDI")
    st.write("上传音频，在本机运行 MuScriptor。转录完成后可下载 MIDI、日志和结果压缩包。")
    uploaded = st.file_uploader("上传纯音乐文件", type=["wav", "mp3", "flac", "m4a", "ogg"], key="transcribe_audio")
    if uploaded:
        st.audio(uploaded)
        st.write(f"文件：**{uploaded.name}** · {uploaded.size / 1024 / 1024:.1f} MB")
        if st.button(
            "开始本地高精度转录", type="primary", use_container_width=True,
            disabled=(model_size == "large" and not allow_large)
        ):
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(uploaded.name).stem)[:50] or "audio"
            task = OUT / f"{datetime.now():%Y%m%d_%H%M%S}_{safe}"
            task.mkdir(parents=True, exist_ok=True)
            audio_path = task / f"input{Path(uploaded.name).suffix.lower() or '.wav'}"
            audio_path.write_bytes(uploaded.getvalue())
            output_dir = task / "score"
            output_dir.mkdir(parents=True, exist_ok=True)
            log_path = task / "transcription.log"
            status = st.status("正在检查模型权重并转录……", expanded=True)
            log_view = st.empty()
            try:
                if make_sheets:
                    uvx = find_uvx()
                    if not uvx:
                        raise RuntimeError("找不到 uvx。请检查 uv 安装及 PATH。")
                    preflight = run_beat_this_preflight()
                    env = os.environ.copy()
                    env["PYTHONUTF8"] = "1"
                    env["PYTHONIOENCODING"] = "utf-8"
                    command = [
                        uvx, "--torch-backend=cu128", "muscriptor", "transcribe",
                        str(audio_path), "--model", model_size,
                        "--format", "sheets", "--output", str(output_dir)
                    ]
                    proc = subprocess.run(command, cwd=str(BASE), env=env, capture_output=True,
                                          text=True, encoding="utf-8", errors="replace")
                    log_text = preflight + "\n" + (proc.stdout or "") + "\n" + (proc.stderr or "")
                    if proc.returncode != 0:
                        raise RuntimeError(f"MuScriptor 退出码 {proc.returncode}\n{log_text}")
                else:
                    midi_path = output_dir / "transcription.mid"
                    log_text = run_muscriptor(audio_path, midi_path, model_size)
                log_path.write_text(log_text, encoding="utf-8")
                log_view.code(log_text[-12000:])
                files = [p for p in output_dir.rglob("*") if p.is_file()]
                if log_path.exists():
                    files.append(log_path)
                manifest = {
                    "version": "1.2.1", "input_file": uploaded.name, "model": model_size,
                    "created_at": datetime.now().isoformat(),
                    "outputs": [str(p.relative_to(task)) for p in files],
                    "hf_endpoint": os.environ.get("HF_ENDPOINT")
                }
                manifest_path = task / "manifest.json"
                manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                files.append(manifest_path)
                if not any(p.suffix.lower() in {".mid", ".midi", ".musicxml"} for p in files):
                    st.warning("命令已完成，但没有找到 MIDI/MusicXML 输出，请检查日志。")
                else:
                    zip_path = save_result_bundle(task, files)
                    status.update(label="转录完成", state="complete")
                    st.success(f"结果保存在：{task}")
                    st.download_button("下载全部转录结果 ZIP", zip_path.read_bytes(),
                                       file_name=zip_path.name, mime="application/zip")
            except Exception as exc:
                status.update(label="转录失败", state="error")
                st.error(str(exc))
                if log_path.exists():
                    st.download_button("下载转录日志", log_path.read_bytes(),
                                       file_name=log_path.name, mime="text/plain")

with tab_quality:
    st.header("MIDI 自动质量检测")
    st.write("检查音符数量、音域、力度、长音、同音重叠、速度事件；可选上传原始音频，寻找长音内部的额外起音候选。检测只提供复核线索，不会静默改写原始 MIDI。")
    quality_midi = st.file_uploader("上传待检测 MIDI", type=["mid", "midi"], key="v121_quality_midi")
    quality_audio = st.file_uploader("可选：上传对应原始音频", type=["wav", "mp3", "flac", "m4a", "ogg"], key="v121_quality_audio")
    if quality_midi and st.button("运行质量检测", key="v121_run_quality", type="primary"):
        try:
            from quality_analysis import analyze_midi, write_quality_report
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                midi_path = td_path / Path(quality_midi.name).name
                midi_path.write_bytes(quality_midi.getvalue())
                audio_path = None
                if quality_audio:
                    audio_path = td_path / Path(quality_audio.name).name
                    audio_path.write_bytes(quality_audio.getvalue())
                report = analyze_midi(midi_path, audio_path)
                summary = report["summary"]
                cols = st.columns(4)
                cols[0].metric("音符数量", summary.get("note_count", 0))
                cols[1].metric("音轨数量", summary.get("track_count", 0))
                cols[2].metric("音域", f'{summary.get("pitch_min_name", "-")} – {summary.get("pitch_max_name", "-")}')
                cols[3].metric("力度取值数", summary.get("velocity_unique_count", 0))
                st.json(summary)
                if report["issues"]:
                    st.subheader("检测发现")
                    for issue in report["issues"]:
                        prefix = {"error": "❌", "warning": "⚠️", "info": "ℹ️"}.get(issue["severity"], "•")
                        st.write(f'{prefix} **{issue["code"]}**：{issue["message"]}')
                else:
                    st.success("没有发现明显结构异常。")
                if report.get("audio_analysis"):
                    st.subheader("音频辅助分析")
                    st.json(report["audio_analysis"])
                for path in write_quality_report(report, td_path / "reports"):
                    st.download_button(
                        f"下载 {path.name}", path.read_bytes(), file_name=path.name,
                        mime="application/json" if path.suffix == ".json" else "text/csv",
                        key=f"quality_download_{path.name}"
                    )
                st.caption("没有人工标注的标准 MIDI，就不能从结构指标推算真实音高准确率。")
        except Exception as exc:
            st.error(f"质量检测失败：{exc}")


with tab_guitar:
    st.header("MIDI 转吉他六线谱")
    st.write("可导入 MIDI 或数字五线谱 MusicXML/MXL；程序将音符映射到吉他弦和品位，并生成六线谱 MusicXML、CSV 和文本 TAB。扫描版 PDF/图片暂不支持直接识谱。")
    tab_midi = st.file_uploader(
        "上传 MIDI 或五线谱文件（.mid / .musicxml / .mxl）",
        type=["mid", "midi", "musicxml", "xml", "mxl"], key="v121_tab_midi"
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        tuning_name = st.selectbox(
            "吉他调弦",
            ["标准调弦 EADGBE", "降半音 EbAbDbGbBbEb", "Drop D DADGBE", "D 标准 DGCFAD"],
            key="v121_tuning"
        )
    with c2:
        max_fret = st.slider("最高使用品位", min_value=12, max_value=24, value=22, key="v121_max_fret")
    with c3:
        tab_tempo = st.number_input(
            "TAB 排版 BPM", min_value=30.0, max_value=300.0, value=120.0,
            step=1.0, key="v121_tab_tempo",
            help="仅用于 MusicXML 小节排版。不要直接把不稳定的原 MIDI tempo map 当作真实节拍。"
        )
    if tab_midi and st.button("转换为吉他六线谱", key="v121_make_tab", type="primary"):
        try:
            from guitar_tab import convert_score_to_tab, write_tab_files, render_ascii_tab
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                source = td_path / Path(tab_midi.name).name
                source.write_bytes(tab_midi.getvalue())
                result = convert_score_to_tab(source, tuning_name=tuning_name, max_fret=max_fret)
                summary = result["summary"]
                cols = st.columns(3)
                cols[0].metric("源 MIDI 音符", summary["source_note_count"])
                cols[1].metric("已分配 TAB", summary["tab_note_count"])
                cols[2].metric("无法分配", summary["unplayable_count"])
                st.subheader("六线谱 TAB 预览（时间网格概览）")
                st.code(render_ascii_tab(result), language="text")
                if result["warnings"]:
                    st.warning("部分和弦超过六个同时发声音符，或存在指法冲突。")
                    st.json(result["warnings"])
                if result["unplayable"]:
                    st.warning("有音符超出当前调弦/品位范围，或无法同时分配到独立琴弦。")
                    st.dataframe(result["unplayable"], use_container_width=True)
                for path in write_tab_files(result, td_path / "tab_output", tempo_bpm=tab_tempo):
                    mime = (
                        "application/vnd.recordare.musicxml+xml" if path.suffix == ".musicxml"
                        else ("text/csv" if path.suffix == ".csv" else "text/plain")
                    )
                    st.download_button(
                        f"下载 {path.name}", path.read_bytes(), file_name=path.name,
                        mime=mime, key=f"tab_download_{path.name}"
                    )
                st.info("MusicXML 包含六线谱 staff-details 和每个音符的 string/fret 技术标记。可用 MuseScore 4 打开，再导出 PDF。TAB 预览网格是时间概览，不是精确节奏排版；正式演奏前请检查指法和声部。")
        except Exception as exc:
            st.error(f"六线谱转换失败：{exc}")

st.divider()
st.caption("v1.2.1 · 原始绝对音高，不自动移调或强制 A4=440Hz。自动扒谱结果仍建议人工听辨校对。")
