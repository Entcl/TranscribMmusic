from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
from datetime import datetime

# Force UTF-8 for Python child processes and Streamlit logs on Windows.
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
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


def find_musescore():
    configured = os.environ.get("MUSCRIPTOR_MUSESCORE")
    candidates = []
    if configured:
        candidates.append(Path(configured))
    for name in ("mscore", "mscore.exe", "MuseScore4.exe", "MuseScore.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    candidates += [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "MuseScore 4" / "bin" / "MuseScore4.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "MuseScore 4" / "MuseScore4.exe",
    ]
    return next((p for p in candidates if p.is_file()), None)


st.set_page_config(page_title="Music Transcriber", page_icon="🎼", layout="wide")
st.title("🎼 Music Transcriber v1.2")
st.caption("本地优先 · 多乐器自动扒谱 · MIDI / MusicXML")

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
        "生成五线谱文件（需要另外安装 MuseScore 4）",
        value=False,
        help="你当前没有安装 MuseScore，所以默认关闭。关闭后仍然执行音频转录并输出 MIDI。"
    )
    if make_sheets and not find_musescore():
        st.error("未检测到 MuseScore 4。请先安装 MuseScore 4，或取消勾选五线谱输出。")
        st.markdown("[下载 MuseScore 4](https://musescore.org/en/download)")
        st.caption("如已安装但未被识别，可设置环境变量 MUSCRIPTOR_MUSESCORE 指向 MuseScore4.exe。")

    st.caption(f"HF_ENDPOINT：{os.environ.get('HF_ENDPOINT', 'huggingface.co 默认端点')}")
    st.info("建议先用 30～60 秒片段测试，成功后再处理完整曲目。")

uploaded = st.file_uploader("上传纯音乐文件", type=["wav", "mp3", "flac", "m4a", "ogg"])
if uploaded:
    st.audio(uploaded)
    st.write(f"文件：**{uploaded.name}** · {uploaded.size / 1024 / 1024:.1f} MB")

    if st.button(
        "开始本地高精度转录",
        type="primary",
        use_container_width=True,
        disabled=(model_size == "large" and not allow_large) or (make_sheets and not find_musescore())
    ):
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(uploaded.name).stem)[:50] or "audio"
        task = OUT / f"{datetime.now():%Y%m%d_%H%M%S}_{safe}"
        task.mkdir(parents=True, exist_ok=True)
        suffix = Path(uploaded.name).suffix.lower() or ".wav"
        audio_path = task / f"input{suffix}"
        audio_path.write_bytes(uploaded.getvalue())
        log_path = task / "transcription.log"
        output_dir = task / "score"
        output_dir.mkdir(exist_ok=True)

        uvx = find_uvx()
        if not uvx:
            st.error("找不到 uvx。请重新打开终端，确认 uv 已安装；也可将 %LOCALAPPDATA%\\Microsoft\\WinGet\\Links 加入 PATH。")
            st.stop()

        status = st.status("阶段 1/2：检查 beat_this 音源分离权重……", expanded=True)
        preflight_log = st.empty()
        child_env = os.environ.copy()
        child_env["PYTHONUTF8"] = "1"
        child_env["PYTHONIOENCODING"] = "utf-8"

        preflight_cmd = [os.sys.executable, str(BASE / "ensure_beat_this.py")]
        try:
            pre = subprocess.Popen(
                preflight_cmd, cwd=str(BASE), env=child_env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1
            )
            pre_lines = []
            while True:
                line = pre.stdout.readline()
                if line:
                    pre_lines.append(line.rstrip())
                    preflight_log.code("\n".join(pre_lines[-18:]))
                if pre.poll() is not None:
                    rest = pre.stdout.read()
                    if rest:
                        pre_lines.extend(rest.splitlines())
                    break
            if pre.returncode != 0:
                log_path.write_text("\n".join(pre_lines), encoding="utf-8")
                status.update(label="beat_this 权重检查/下载失败", state="error")
                st.error("未启动转录。请检查上方日志中的网络或 checkpoint 错误；修复后重新点击即可。")
                st.stop()
        except Exception as exc:
            status.update(label="beat_this 权重检查失败", state="error")
            st.exception(exc)
            st.stop()

        cmd = [uvx, "--torch-backend=cu128", "muscriptor", "transcribe",
               str(audio_path), "--model", model_size]
        if make_sheets:
            cmd += ["--format", "sheets", "--output", str(output_dir)]
        else:
            midi_output_path = output_dir / "transcription.mid"
            cmd += ["--output", str(midi_output_path)]

        status.update(label="阶段 2/2：MuScriptor 正在转录音频……", state="running")
        st.caption("首次运行会下载模型权重；下载期间请保持程序运行。日志会持续刷新。")
        log_view = st.empty()
        all_lines = pre_lines[:]
        start = time.time()
        try:
            proc = subprocess.Popen(
                cmd, cwd=str(BASE), env=child_env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1
            )
            while True:
                line = proc.stdout.readline()
                if line:
                    all_lines.append(line.rstrip())
                    log_view.code("\n".join(all_lines[-35:]))
                if proc.poll() is not None:
                    rest = proc.stdout.read()
                    if rest:
                        all_lines.extend(rest.splitlines())
                    break
            log_path.write_text("\n".join(all_lines), encoding="utf-8")
            elapsed = time.time() - start

            if proc.returncode == 0:
                status.update(label=f"转录完成，用时 {elapsed/60:.1f} 分钟", state="complete")
                files = [p for p in output_dir.rglob("*") if p.is_file()]
                files += [p for p in task.glob("*.mid")]
                files += [p for p in task.glob("*.musicxml")]
                files = sorted(set(files))
                if files:
                    st.success(f"生成 {len(files)} 个文件")
                    for p in files:
                        st.write(f"- `{p.relative_to(task)}`（{p.stat().st_size/1024:.1f} KB）")
                    zip_path = task / "transcription_results.zip"
                    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                        for p in files + [log_path]:
                            if p.exists():
                                zf.write(p, p.relative_to(task))
                    st.download_button("下载全部转录结果 ZIP", zip_path.read_bytes(),
                                       file_name=zip_path.name, mime="application/zip")
                else:
                    st.warning("命令成功结束，但未在预期目录找到输出文件。请查看日志。")
                manifest = {
                    "input_file": uploaded.name, "model": model_size, "command": cmd,
                    "elapsed_seconds": round(elapsed, 2),
                    "created_at": datetime.now().isoformat(),
                    "outputs": [str(p.relative_to(task)) for p in files],
                    "hf_endpoint": os.environ.get("HF_ENDPOINT")
                }
                (task / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                status.update(label=f"转录失败（退出码 {proc.returncode}）", state="error")
                st.error("请查看日志。若提示 CUDA out of memory，请切换 small；若模型下载失败，请检查 HF_ENDPOINT 和 Hugging Face 登录状态。")
        except Exception as exc:
            status.update(label="发生错误", state="error")
            st.exception(exc)

st.divider()
st.subheader("第二份 MIDI：导入并比较")
st.write("可导入云端或另一模型生成的 MIDI，做音符事件对照。当前仅比较，不自动融合，避免重复音符和错误声部。")
local_midi = st.file_uploader("第一份 MIDI（.mid）", type=["mid", "midi"], key="local_midi")
second_midi = st.file_uploader("第二份 MIDI（.mid）", type=["mid", "midi"], key="second_midi")
if local_midi and second_midi and st.button("比较两份 MIDI"):
    try:
        import pretty_midi
        with tempfile.TemporaryDirectory() as td:
            lp, sp = Path(td) / "first.mid", Path(td) / "second.mid"
            lp.write_bytes(local_midi.getvalue())
            sp.write_bytes(second_midi.getvalue())
            first = pretty_midi.PrettyMIDI(str(lp))
            second = pretty_midi.PrettyMIDI(str(sp))

            def events(pm):
                result = []
                for ti, inst in enumerate(pm.instruments):
                    for n in inst.notes:
                        result.append((int(n.pitch), float(n.start), float(n.end), ti, inst.program, inst.is_drum))
                return result

            a, b = events(first), events(second)
            used, matches = set(), []
            for x in a:
                candidates = [(abs(x[1] - y[1]), j, y) for j, y in enumerate(b)
                              if j not in used and x[0] == y[0] and abs(x[1] - y[1]) <= 0.10]
                if candidates:
                    _, j, y = min(candidates)
                    used.add(j)
                    matches.append((x, y))
            st.metric("第一份音符数", len(a))
            st.metric("第二份音符数", len(b))
            st.metric("音高相同且起音差 ≤100ms", len(matches))
            st.write(f"第一份匹配率：{len(matches)/len(a):.1%}" if a else "第一份无音符")
            st.write(f"第二份匹配率：{len(matches)/len(b):.1%}" if b else "第二份无音符")
            st.caption("该值是粗略匹配率，不是标准准确率；尚未校正声部、力度、时值和重复音符。")
    except Exception as exc:
        st.error(f"比较失败：{exc}")



st.divider()
st.header("v1.2 · MIDI 自动质量检测")
st.write("检查音符数量、音域、力度、长音、同音重叠、速度事件；可选上传原始音频，寻找长音内部的起音候选。检测只给出复核线索，不会自动改写原始 MIDI。")
quality_midi = st.file_uploader("上传待检测 MIDI", type=["mid", "midi"], key="v12_quality_midi")
quality_audio = st.file_uploader("可选：上传对应原始音频（用于辅助检查重复音合并）", type=["wav", "mp3", "flac", "m4a", "ogg"], key="v12_quality_audio")
if quality_midi and st.button("运行质量检测", key="v12_run_quality", type="primary"):
    try:
        from quality_analysis import analyze_midi, write_quality_report
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            mp = td_path / quality_midi.name
            mp.write_bytes(quality_midi.getvalue())
            ap = None
            if quality_audio:
                ap = td_path / quality_audio.name
                ap.write_bytes(quality_audio.getvalue())
            report = analyze_midi(mp, ap)
            summary = report["summary"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("音符数量", summary.get("note_count", 0))
            c2.metric("音轨数量", summary.get("track_count", 0))
            c3.metric("音域", f'{summary.get("pitch_min_name", "-")} – {summary.get("pitch_max_name", "-")}')
            c4.metric("力度取值数", summary.get("velocity_unique_count", 0))
            st.json({k: v for k, v in summary.items()})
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
            paths = write_quality_report(report, td_path / "reports")
            for p in paths:
                st.download_button(f"下载 {p.name}", p.read_bytes(), file_name=p.name,
                                   mime="application/json" if p.suffix == ".json" else "text/csv",
                                   key=f"download_{p.name}")
            st.caption("提醒：没有人工标注的标准 MIDI，就不能从这些结构指标推算真实音高准确率。")
    except Exception as exc:
        st.error(f"质量检测失败：{exc}")

st.divider()
st.header("v1.2 · MIDI 转吉他六线谱 TAB")
st.write("可直接导入 MIDI，或导入数字五线谱 MusicXML/MXL；程序将每个音符映射到吉他弦和品位，并生成六线谱 MusicXML、CSV 和文本 TAB。默认标准调弦 EADGBE。扫描版 PDF/图片暂不支持直接识谱。")
tab_midi = st.file_uploader("上传 MIDI 或五线谱文件（.mid / .musicxml / .mxl）", type=["mid", "midi", "musicxml", "xml", "mxl"], key="v12_tab_midi")
tab_col1, tab_col2, tab_col3 = st.columns(3)
with tab_col1:
    tuning_name = st.selectbox("吉他调弦", ["标准调弦 EADGBE", "降半音 EbAbDbGbBbEb", "Drop D DADGBE", "D 标准 DGCFAD"], key="v12_tuning")
with tab_col2:
    max_fret = st.slider("最高使用品位", min_value=12, max_value=24, value=22, key="v12_max_fret")
with tab_col3:
    tab_tempo = st.number_input("TAB 排版 BPM", min_value=30.0, max_value=300.0, value=120.0, step=1.0, key="v12_tab_tempo",
                                help="仅用于 MusicXML 小节排版。当前 MIDI 的速度事件可能不可靠，建议按原曲节拍手动设定。")
if tab_midi and st.button("转换为吉他六线谱", key="v12_make_tab", type="primary"):
    try:
        from guitar_tab import convert_score_to_tab, write_tab_files, render_ascii_tab
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            mp = td_path / tab_midi.name
            mp.write_bytes(tab_midi.getvalue())
            result = convert_score_to_tab(mp, tuning_name=tuning_name, max_fret=max_fret)
            summary = result["summary"]
            c1, c2, c3 = st.columns(3)
            c1.metric("源 MIDI 音符", summary["source_note_count"])
            c2.metric("已分配 TAB", summary["tab_note_count"])
            c3.metric("无法分配", summary["unplayable_count"])
            st.subheader("六线谱 TAB 预览（时间网格概览）")
            st.code(render_ascii_tab(result), language="text")
            if result["warnings"]:
                st.warning("部分和弦超过六个同时发声音符，或存在指法冲突。请检查下方报告。")
                st.json(result["warnings"])
            if result["unplayable"]:
                st.warning("有音符超出当前调弦/品位范围，或无法同时分配到独立琴弦。")
                st.dataframe(result["unplayable"], use_container_width=True)
            files = write_tab_files(result, td_path / "tab_output", tempo_bpm=tab_tempo)
            for p in files:
                mime = "application/vnd.recordare.musicxml+xml" if p.suffix == ".musicxml" else ("text/csv" if p.suffix == ".csv" else "text/plain")
                st.download_button(f"下载 {p.name}", p.read_bytes(), file_name=p.name, mime=mime,
                                   key=f"tab_download_{p.name}")
            st.info("MusicXML 包含六线谱 staff-details 和每个音符的 string/fret 技术标记。可用 MuseScore 4 打开，再导出 PDF。TAB 预览网格是时间概览，不是精确节奏排版；正式演奏前请检查指法和声部。")
    except Exception as exc:
        st.error(f"六线谱转换失败：{exc}")


st.divider()
st.caption("v1.2 · 原始绝对音高，不自动移调或强制 A4=440Hz。自动扒谱结果仍建议人工听辨校对。")
