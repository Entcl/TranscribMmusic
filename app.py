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
st.title("🎼 Music Transcriber v1.1.1")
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
        output_dir.mkdir(parents=True, exist_ok=True)

        # MuScriptor CLI 约定：--format midi 时 --output 是 MIDI 文件路径；
        # --format sheets 时 --output 是（必须为空或不存在的）输出目录。
        midi_path = output_dir / "transcription.mid"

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
            cmd += ["--format", "midi", "--output", str(midi_path)]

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
st.caption("v1.1.1 · 原始绝对音高，不自动移调或强制 A4=440Hz。自动扒谱结果仍建议人工听辨校对。")
