# Music Transcriber v1.2

[中文](#中文) · [English](#english)

一个本地优先的 Windows 自动扒谱工具：上传音频，在本机运行 [MuScriptor](https://github.com/muscriptor/muscriptor)，下载 MIDI、质量报告与吉他六线谱。

> 自动扒谱结果仅供参考，请务必人工听辨校对。

## 中文

### 功能

- **本地转录**：Streamlit 网页界面，音频在本机处理，不上传到服务器。支持 WAV / MP3 / FLAC / M4A / OGG。
- **MuScriptor 模型**：`small`、`medium`（默认）、`large`；输出 MIDI、转录日志、`manifest.json`，可打包成 ZIP 下载。
- **MIDI 质量检测**：统计音符数、轨道数、音域、力度与时值；提示长音、同音重叠、异常 tempo map、缺失调号/拍号；可选上传原始音频，用 librosa 查找长音内部的额外起音候选。导出 `quality_report.json` 与 `note_events.csv`。
- **MIDI 转吉他六线谱**：支持 `.mid` / `.midi` / `.musicxml` / `.xml` / `.mxl`；标准 EADGBE、降半音、Drop D、D 标准调弦；可调最高品位；导出 `guitar_tab.musicxml`、`guitar_tab_events.csv`、`guitar_tab.txt`，可用 MuseScore 4 打开并导出 PDF。
- **双 MIDI 对照**：比较两份 MIDI 的音高相同且起音差 ≤100ms 的事件，给出粗略匹配率；不自动融合，避免重复音符。
- **权重自检与修复**：转录前检查 beat_this 权重大小与 ZIP 完整性，损坏时用 `curl -L -C -` 断点续传。
- **国内网络适配**：默认使用 Hugging Face 镜像 `https://hf-mirror.com`；若已设置 `HF_ENDPOINT`，不覆盖。

### 环境要求

- Windows 10/11（在 Windows 11 上测试）。
- 推荐 Python 3.11 / 3.12（3.14.6 也已实测可用）。
- NVIDIA 显卡与 CUDA；在 RTX 3060 Laptop（6GB 显存）上用 `medium` 实测通过。
- [uv](https://docs.astral.sh/uv/)：`winget install --id=astral-sh.uv -e`。
- Windows 自带的 `curl.exe`（仅在修复权重时需要）。
- 可选：[MuseScore 4](https://musescore.org/en/download)，仅在需要五线谱输出时安装。

首次使用前，需在 [MuScriptor 的 Hugging Face 组织页面](https://huggingface.co/organizations/muscriptor) 接受模型许可，并登录一次。

### 安装与启动

**最简单的方式：双击 `一键启动.bat`。** 固定进入 `D:\SOF\TranscribMmusic`，按以下顺序复用解释器：`TRANSCRIBER_PYTHON` → 项目 `.venv` → 已知环境路径；只有都不存在时才新建 `.venv`。缺少依赖时会在同一个环境里补装 Streamlit 与 v1.2 分析依赖，然后启动 Streamlit。

也可以在项目目录打开 PowerShell 手动安装：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements_v1_2_additions.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

若 `uv` 刚安装而当前窗口找不到，请重新打开 PowerShell。

登录 Hugging Face（只需一次）：

```powershell
uvx hf auth login
```

浏览器打开 Streamlit 输出的本地地址（通常是 `http://localhost:8599`）。

### PyCharm 配置

把 `File → Settings → Project → Python Interpreter` 设为项目解释器 `.venv\Scripts\python.exe`。不要用普通的 Python Run 直接运行 `app.py`，Streamlit 应用必须通过 Streamlit 启动。若报 `ModuleNotFoundError: No module named 'streamlit'`，说明解释器选错了，用同一个解释器执行上面的 pip 安装命令。

### 使用流程

1. 上传音频文件（建议先用 30～60 秒片段）。
2. 选择模型；默认 `medium`，6GB 显存不建议选 `large`。
3. 点击“开始本地高精度转录”，实时查看日志；成功后下载结果 ZIP。
4. 在“MIDI 自动质量检测”区域上传 MIDI，可附加原始音频做起音辅助分析，导出质量报告。
5. 在“MIDI 转吉他六线谱 TAB”区域上传 MIDI / MusicXML，选择调弦和最高品位，导出六线谱文件。
6. 在“第二份 MIDI：导入并比较”区域对照两份 MIDI。

每次转录的结果保存在 `outputs/<时间戳>/`：输入音频、`transcription.log`、`manifest.json`、生成的乐谱文件与 ZIP 包。`outputs/` 已加入 `.gitignore`，不会上传。

beat_this 权重位置：

```
%USERPROFILE%\.cache\torch\hub\checkpoints\beat_this-final0.ckpt
```

`ensure_beat_this.py` 会检查其大小是否为 81,058,141 字节、ZIP 是否完整；缺失或损坏时自动续传，不会把残缺文件交给 PyTorch 加载。

### 项目结构

| 路径 | 用途 |
| --- | --- |
| `app.py` | Streamlit 界面与转录流程 |
| `guitar_tab.py` | MIDI / MusicXML 转吉他六线谱 |
| `quality_analysis.py` | MIDI 质量诊断与音频辅助分析 |
| `ensure_beat_this.py` | beat_this 权重校验与续传下载 |
| `install.ps1` | 依赖安装脚本 |
| `start.bat` / `一键启动.bat` / `pycharm_setup_and_run.bat` | 启动脚本 |
| `requirements.txt` | 界面依赖 |
| `requirements_v1_2_additions.txt` | v1.2 分析依赖 |
| `outputs/` | 本地生成结果（不入库） |

### 已知限制

- 质量检测是启发式诊断，不等于标准转录准确率；没有人工标注的 Ground Truth MIDI，无法计算真实音高准确率。
- 音频起音检测可能把伴奏变化、和弦变化或泛音当作起音候选；只提示，不自动拆分或改写 MIDI。
- TAB 指法是启发式优化，复杂和弦、跨声部作品和演奏习惯仍需人工复核。
- 扫描版 PDF、图片目前不能直接识谱，请先转成 MusicXML，或用扒谱结果的 MIDI 输入。
- MusicXML 的小节排版 BPM 可在界面调整；不要把原 MIDI 中不稳定的 tempo map 当作真实节拍。
- 五线谱输出需要 MuseScore 4；未安装时默认关闭该选项，转录仍会输出 MIDI。若 MuseScore 在特殊路径，可设置环境变量 `MUSCRIPTOR_MUSESCORE` 指向 `MuseScore4.exe`。
- 原始绝对音高，不自动移调或强制 A4=440Hz。暂不自动融合 `small` / `medium` 的音符。

### 版本记录

- **v1.2**：新增 MIDI 自动质量检测、MIDI 转吉他六线谱；一键启动优先复用已有解释器；离线测试中 627/627 个音符可映射到弦/品位，生成的 MusicXML 可解析并读回 627 个音符。
- **v1.1.1**：固定项目目录与 `一键启动.bat`；修复 Windows 子进程乱码（UTF-8 环境变量、ASCII 日志）；修复 MuseScore 未安装时的 sheets 报错，默认关闭五线谱输出。
- **v1.1**：`install.ps1` 支持绕过执行策略；启动脚本自动补 WinGet Links；新增 `ensure_beat_this.py`；转录前检查权重；默认 `medium` 并对 `large` 给出显存警告。

### 许可

基于 [MuScriptor](https://github.com/muscriptor/muscriptor) 构建，使用 [Apache License 2.0](LICENSE)。

---

## English

### Features

- **Local transcription**: a Streamlit UI running on localhost; audio is processed on your machine, never uploaded. Accepts WAV / MP3 / FLAC / M4A / OGG.
- **MuScriptor models**: `small`, `medium` (default), `large`. Outputs MIDI, a transcription log and `manifest.json`, downloadable as a ZIP.
- **MIDI quality analysis**: note/track counts, pitch range, velocity and duration statistics; flags long notes, overlapping unisons, abnormal tempo maps and missing key/time metadata. Optionally uploads the original audio and uses librosa to find extra onsets inside long notes. Exports `quality_report.json` and `note_events.csv`.
- **MIDI to guitar TAB**: accepts `.mid` / `.midi` / `.musicxml` / `.xml` / `.mxl`; standard EADGBE, half-step down, Drop D and D standard tunings; configurable maximum fret. Exports `guitar_tab.musicxml`, `guitar_tab_events.csv` and `guitar_tab.txt`; open the MusicXML in MuseScore 4 to export PDF.
- **Two-MIDI comparison**: counts events with the same pitch and onset within 100 ms; informational only, no automatic merging.
- **Checkpoint preflight**: verifies the `beat_this` size and ZIP integrity before transcription, resuming a corrupt download with `curl -L -C -`.
- **China-friendly networking**: defaults to `https://hf-mirror.com`; an existing `HF_ENDPOINT` is respected.

### Requirements

- Windows 10/11 (tested on Windows 11).
- Python 3.11 or 3.12 recommended (3.14.6 also tested).
- NVIDIA GPU with CUDA; verified on an RTX 3060 Laptop (6 GB) with `medium`.
- [uv](https://docs.astral.sh/uv/): `winget install --id=astral-sh.uv -e`.
- Windows built-in `curl.exe` (only needed for checkpoint repair).
- Optional: [MuseScore 4](https://musescore.org/en/download) for sheet music output.

Accept the model license on the [MuScriptor Hugging Face organization page](https://huggingface.co/organizations/muscriptor) and sign in once before the first download.

### Install and run

**Easiest: double-click `一键启动.bat`.** It always enters `D:\SOF\TranscribMmusic`, reuses `TRANSCRIBER_PYTHON` → project `.venv` → known environment paths in that order, and only creates a new `.venv` if none exists. Missing dependencies are installed into the chosen environment, then Streamlit starts.

Manual setup in PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements_v1_2_additions.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Reopen PowerShell if `uv` was just installed and is not found. Sign in once:

```powershell
uvx hf auth login
```

Open the local URL printed by Streamlit (usually `http://localhost:8599`).

### PyCharm

Set `File → Settings → Project → Python Interpreter` to `.venv\Scripts\python.exe`. Do not run `app.py` with the plain Python run button — Streamlit apps must be launched through Streamlit. If you get `ModuleNotFoundError: No module named 'streamlit'`, the wrong interpreter is selected; run the pip commands above with the correct one.

### Usage

1. Upload an audio file (start with a 30–60 second clip).
2. Pick a model; `medium` is the default and `large` is likely to run out of VRAM on 6 GB GPUs.
3. Click **开始本地高精度转录** and watch the live log; download the ZIP when it succeeds.
4. Under **MIDI 自动质量检测**, upload a MIDI (optionally the original audio) and export the quality report.
5. Under **MIDI 转吉他六线谱 TAB**, upload MIDI / MusicXML, choose tuning and max fret, then export TAB files.
6. Use **第二份 MIDI：导入并比较** to compare two MIDI files.

Each run writes to `outputs/<timestamp>/`: the input audio, `transcription.log`, `manifest.json`, generated scores and a ZIP. `outputs/` is in `.gitignore` and is never uploaded.

The `beat_this` checkpoint lives at:

```
%USERPROFILE%\.cache\torch\hub\checkpoints\beat_this-final0.ckpt
```

`ensure_beat_this.py` checks that it is 81,058,141 bytes and a valid ZIP; a missing or corrupt file is resumed automatically instead of being passed to PyTorch.

### Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit UI and transcription workflow |
| `guitar_tab.py` | MIDI / MusicXML to guitar TAB |
| `quality_analysis.py` | MIDI diagnostics and audio-assisted analysis |
| `ensure_beat_this.py` | Checkpoint verification and resumable downloader |
| `install.ps1` | Dependency installer |
| `start.bat` / `一键启动.bat` / `pycharm_setup_and_run.bat` | Launch helpers |
| `requirements.txt` | UI dependencies |
| `requirements_v1_2_additions.txt` | v1.2 analysis dependencies |
| `outputs/` | Generated results (local only, excluded from Git) |

### Known limitations

- Quality analysis is heuristic, not a transcription accuracy score; without human-annotated Ground Truth MIDI, real note accuracy cannot be computed.
- Audio onset detection may treat accompaniment changes, chord changes or overtones as onset candidates; results are hints only and never rewrite the MIDI.
- TAB fingering is heuristically optimized; complex chords, multi-voice pieces and playing habits still need human review.
- Scanned PDFs and images cannot be read directly; convert them to MusicXML first, or use MIDI from a transcription.
- The BPM used for MusicXML layout is adjustable in the UI; do not treat an unstable source tempo map as the true tempo.
- Sheet output requires MuseScore 4; without it the option is off by default and transcription still produces MIDI. Set `MUSCRIPTOR_MUSESCORE` to the full path of `MuseScore4.exe` if it is installed in a non-standard location.
- Absolute pitch is preserved; no automatic transposition or A4=440 enforcement. No automatic merging of `small` / `medium` notes yet.

### Version history

- **v1.2**: added MIDI quality analysis and MIDI-to-guitar-TAB; the launcher prefers existing interpreters. In offline tests all 627 notes mapped to string/fret positions, and the generated MusicXML parsed back to 627 notes.
- **v1.1.1**: fixed project directory and `一键启动.bat`; fixed Windows child-process mojibake (UTF-8 env vars, ASCII logs); fixed the sheets error when MuseScore is absent by defaulting that option off.
- **v1.1**: `install.ps1` supports execution-policy bypass; launcher adds WinGet Links to PATH; added `ensure_beat_this.py` and preflight checks; default model `medium` with a VRAM warning for `large`.

### Credits & license

Powered by [MuScriptor](https://github.com/muscriptor/muscriptor). Released under the [Apache License 2.0](LICENSE).
