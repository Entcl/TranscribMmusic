# Music Transcriber v1.2.1（核心版）

[中文](#中文) · [English](#english)

本地优先的 Windows 自动扒谱工具：上传音频，在本机运行 [MuScriptor](https://github.com/muscriptor/muscriptor)，再对生成的 MIDI 做质量检测与吉他六线谱转换。

> 自动扒谱结果仅供参考，请人工听辨校对。

## 中文

### 功能

- **音频转 MIDI**：Streamlit 界面，音频在本机处理。支持 WAV / MP3 / FLAC / M4A / OGG，输出 MIDI、日志、`manifest.json` 和结果 ZIP。
- **MIDI 质量检测**：统计音符数、轨道数、音域、力度与时值；提示长音、同音重叠、异常 tempo map、缺失调号/拍号；可选上传原始音频，用 librosa 查找长音内部的起音候选。导出 `quality_report.json` 与 `note_events.csv`。
- **MIDI 转吉他六线谱**：支持 `.mid` / `.midi` / `.musicxml` / `.xml` / `.mxl`；标准 EADGBE、降半音、Drop D、D 标准调弦；可调最高品位。导出 `guitar_tab.musicxml`、`guitar_tab_events.csv`、`guitar_tab.txt`，可用 MuseScore 4 打开并导出 PDF。
- **权重自检与修复**：转录前检查 beat_this 权重大小和 ZIP 完整性，损坏时用 `curl -L -C -` 断点续传。
- **国内网络适配**：默认 `HF_ENDPOINT=https://hf-mirror.com`；已有设置不覆盖。

本核心版**不包含**双 MIDI 对照、局部音频/MIDI 对齐诊断、局部裁切与重新转录、候选 MIDI 回填。

### 环境要求

- Windows 10/11；推荐 Python 3.11 / 3.12（3.14.6 也实测过）。
- NVIDIA 显卡与 CUDA；RTX 3060 Laptop（6GB）用 `medium` 实测可运行，`large` 很可能显存不足。
- [uv](https://docs.astral.sh/uv/)：`winget install --id=astral-sh.uv -e`。
- Windows 自带 `curl.exe`（仅在修复权重时需要）。
- 可选：[MuseScore 4](https://musescore.org/en/download)，仅在需要五线谱时安装。

首次使用前在 [MuScriptor 的 Hugging Face 页面](https://huggingface.co/organizations/muscriptor) 接受模型许可，并登录一次。

### 安装与启动

双击 `一键启动.bat`：固定进入 `D:\SOF\TranscribMmusic`，按 `TRANSCRIBER_PYTHON` → 项目 `.venv` → 已知环境路径的顺序复用解释器，缺少依赖时在同一环境补装，然后启动 Streamlit。

手动安装：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements_v1_2_additions.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

登录 Hugging Face（只需一次）：

```powershell
uvx hf auth login
```

### PyCharm

把项目解释器设为 `.venv\Scripts\python.exe`，不要用普通 Python Run 直接运行 `app.py`。若报 `ModuleNotFoundError: No module named 'streamlit'`，说明解释器选错了，用同一个解释器执行上面的 pip 命令。

### 使用流程

1. 在「音频转 MIDI」上传音频，建议先用 30～60 秒片段；选模型（默认 `medium`），点击转录并下载 ZIP。
2. 在「MIDI 自动质量检测」上传 MIDI，可附加原始音频，导出质量报告。
3. 在「MIDI 转吉他六线谱」上传 MIDI / MusicXML，选调弦和最高品位，导出六线谱文件。

结果保存在 `outputs/<时间戳>/`；`outputs/` 已在 `.gitignore` 中，不会上传。

beat_this 权重位置：

```
%USERPROFILE%\.cache\torch\hub\checkpoints\beat_this-final0.ckpt
```

`ensure_beat_this.py` 会校验其是否为 81,058,141 字节且 ZIP 完整，缺失或损坏时自动续传。

### 项目结构

| 路径 | 用途 |
| --- | --- |
| `app.py` | 三个页面的 Streamlit 界面与流程 |
| `quality_analysis.py` | MIDI 质量诊断与音频辅助分析 |
| `guitar_tab.py` | MIDI / MusicXML 转吉他六线谱 |
| `ensure_beat_this.py` | beat_this 权重校验与续传下载 |
| `install.ps1` | 依赖安装 |
| `start.bat` / `一键启动.bat` / `pycharm_setup_and_run.bat` | 启动脚本 |
| `requirements.txt` / `requirements_v1_2_additions.txt` | Python 依赖 |
| `outputs/` | 本地结果（不入库） |

### 已知限制

- 质量检测是启发式诊断，不是音高准确率；没有人工标注的 Ground Truth MIDI 就无法计算真实准确率。
- 音频起音检测可能把伴奏变化、和弦变化或泛音当作起音候选，只提示，不改写 MIDI。
- TAB 指法是启发式优化，复杂和弦、跨声部和演奏习惯仍需人工复核。
- 扫描版 PDF、图片不能直接识谱；请先转成 MusicXML 或用 MIDI 输入。
- 五线谱输出需要 MuseScore 4；未安装时保持关闭，转录仍输出 MIDI。特殊路径可设 `MUSCRIPTOR_MUSESCORE` 指向 `MuseScore4.exe`。
- 保留原始绝对音高，不自动移调或强制 A4=440Hz；不自动融合不同模型的音符。

### 版本记录

- **v1.2.1（core）**：只保留音频转 MIDI、质量检测、吉他六线谱三个页面；移除双 MIDI 对照、局部对齐与重扒。源码通过语法编译；构建环境没有 Streamlit，未做 Windows 端到端实测。
- **v1.2**：新增 MIDI 质量检测和吉他六线谱；离线测试中 627 个音符全部可映射到弦/品位。
- **v1.1.1**：固定项目目录与一键启动；修复 Windows 子进程乱码和 MuseScore 缺失时的 sheets 报错。
- **v1.1**：安装脚本支持绕过执行策略；新增 beat_this 权重自检；默认 `medium`。

### 许可

基于 [MuScriptor](https://github.com/muscriptor/muscriptor)，使用 [Apache License 2.0](LICENSE)。

---

## English

### Features

- **Audio to MIDI**: Streamlit UI; audio is processed locally. Accepts WAV / MP3 / FLAC / M4A / OGG and outputs MIDI, logs, `manifest.json` and a result ZIP.
- **MIDI quality analysis**: note/track counts, pitch range, velocity and duration statistics; flags long notes, overlapping unisons, unstable tempo maps and missing key/time metadata. Optionally uses librosa on the original audio to find onset candidates inside long notes. Exports `quality_report.json` and `note_events.csv`.
- **MIDI to guitar TAB**: accepts `.mid` / `.midi` / `.musicxml` / `.xml` / `.mxl`; EADGBE, half-step down, Drop D and D standard; configurable max fret. Exports `guitar_tab.musicxml`, `guitar_tab_events.csv` and `guitar_tab.txt`.
- **Checkpoint preflight**: verifies `beat_this` size and ZIP integrity, resuming corrupt downloads with `curl -L -C -`.
- **China-friendly networking**: defaults to `https://hf-mirror.com`; an existing `HF_ENDPOINT` is respected.

This core build **does not include** two-MIDI comparison, local audio/MIDI alignment, local re-transcription or candidate-MIDI merging.

### Requirements

- Windows 10/11; Python 3.11 or 3.12 recommended (3.14.6 also tested).
- NVIDIA GPU with CUDA; tested on RTX 3060 Laptop (6 GB) with `medium`. `large` is likely to OOM.
- [uv](https://docs.astral.sh/uv/): `winget install --id=astral-sh.uv -e`.
- Windows built-in `curl.exe` (only for checkpoint repair).
- Optional: [MuseScore 4](https://musescore.org/en/download) for sheet output.

Accept the model license on the [MuScriptor Hugging Face page](https://huggingface.co/organizations/muscriptor) and sign in once.

### Install and run

Double-click `一键启动.bat`: it enters `D:\SOF\TranscribMmusic`, reuses `TRANSCRIBER_PYTHON` → project `.venv` → known environments in that order, installs missing dependencies and starts Streamlit.

Manual setup:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements_v1_2_additions.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
uvx hf auth login
```

### PyCharm

Set the project interpreter to `.venv\Scripts\python.exe`. Do not run `app.py` with the plain Python run button. If you get `ModuleNotFoundError: No module named 'streamlit'`, the wrong interpreter is selected.

### Usage

1. Under **音频转 MIDI**, upload audio (30–60 s clip first), pick a model (`medium` default) and transcribe; download the ZIP.
2. Under **MIDI 自动质量检测**, upload a MIDI (optionally the original audio) and export the quality report.
3. Under **MIDI 转吉他六线谱**, upload MIDI / MusicXML, choose tuning and max fret, then export TAB files.

Results go to `outputs/<timestamp>/`; `outputs/` is gitignored and never uploaded. The `beat_this` checkpoint is verified by `ensure_beat_this.py` at `%USERPROFILE%\.cache\torch\hub\checkpoints\beat_this-final0.ckpt`.

### Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Three-page Streamlit UI |
| `quality_analysis.py` | MIDI diagnostics and audio-assisted analysis |
| `guitar_tab.py` | MIDI / MusicXML to guitar TAB |
| `ensure_beat_this.py` | Checkpoint verification and resumable download |
| `install.ps1`, `*.bat` | Install and launch helpers |
| `requirements*.txt` | Python dependencies |
| `outputs/` | Generated results (local only) |

### Known limitations

- Quality analysis is heuristic, not a note accuracy score; no Ground Truth MIDI means no real accuracy measurement.
- Onset candidates may come from accompaniment or overtones; they are hints only and never rewrite the MIDI.
- TAB fingering is heuristic and needs human review for complex chords and multi-voice pieces.
- Scanned PDFs and images cannot be read directly; convert to MusicXML first.
- Sheet output requires MuseScore 4; set `MUSCRIPTOR_MUSESCORE` for non-standard paths.
- Absolute pitch is preserved; no automatic transposition or A4=440 enforcement.

### Version history

- **v1.2.1 (core)**: keeps only the three pages above; removes two-MIDI comparison and local re-transcription. Source passed syntax compilation; no Windows end-to-end test in the build environment.
- **v1.2**: added MIDI quality analysis and guitar TAB; 627/627 notes mapped to string/fret in offline tests.
- **v1.1.1**: fixed project directory, launcher, Windows mojibake and the MuseScore-missing sheets error.
- **v1.1**: install-script bypass, beat_this preflight, default `medium`.

### Credits & license

Powered by [MuScriptor](https://github.com/muscriptor/muscriptor). Released under the [Apache License 2.0](LICENSE).
