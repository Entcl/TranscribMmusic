# Music Transcriber v1.2.1（核心版）

[中文](#中文) · [English](#english)

本地优先的 Windows 自动扒谱工具：上传音频，在本机运行 [MuScriptor](https://github.com/muscriptor/muscriptor)，再对生成的 MIDI 做质量检测与吉他六线谱转换。

> 自动扒谱结果仅供参考，请人工听辨校对。

## 新版独立多声部引擎（2.0.0-alpha.1）

仓库现在包含一套**独立于旧 MuScriptor 调用链**的新引擎，位于
`transcription_engine/`。旧版实现保留不变；启动 `app.py` 后，第一个标签页是
`✨ 新版多声部引擎（独立）`，第二个标签页是 `🎧 旧版 MuScriptor`，可直接切换。
新引擎也可完全脱离 Streamlit 运行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements_transcription.txt
.\.venv\Scripts\python.exe -m transcription_engine "input.wav" --output-dir outputs\my_song
.\.venv\Scripts\python.exe -m streamlit run app.py
```

它输出未经量化的原始 MIDI（默认）与可选量化 MIDI，包含多音高活动检测、
Basic Pitch ONNX（高精度）/ 内置 CQT 谐波 KL-NMF（快速）、独立起音与可变速
节拍/Tempo Map、泛音证据过滤、声部归属、**可选误识别清理（关闭/轻度/中度，
默认轻度）**、MIDI 回读验证、模型断点续传下载与 SHA256 校验。清理只生成
单独的 `cleaned.mid`、`notes_cleaned.json/csv` 与 `cleanup_report.json`（含
清理前后音符数和每个被过滤音符的音高/时间/置信度/原因）；`raw.mid` 与原始
节奏、量化行为保持不变，疑似但证据不足的音符只加诊断标记不删除。完整算法、
参数、真实 GuitarSet 与合成基准结果、限制见
[docs/transcription_engine.md](docs/transcription_engine.md)；
模型/数据许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

**第三阶段新增（不改变默认配置与识别/清理基线）**：结果页新增“清理结果 A/B 验证”
（同一音源、同一次识别生成原始/off、light、medium 三份结果），对比音符数、声部数、
音域与时长分布，逐条显示被过滤音符的时间/音高/原因，支持同一钢琴音色渲染三份 MIDI
试听，以及直接试听被过滤音符对应的原始音频局部片段；A/B 产物只写入独立 `ab/`
目录，不覆盖 `raw.mid`。命令行可用
`.\.venv\Scripts\python.exe -m transcription_engine ab <音频> --output-dir outputs\ab_demo`
或 `python -m transcription_engine piano-benchmark --suite all --output-dir outputs\piano_regression`
运行钢琴专项回归（10 类确定性合成钢琴 + 3 段真实 MAESTRO/ASAP 标注录音，合成与真实
分组统计、绝不混算）。报告见 [钢琴专项回归报告](docs/benchmarks/piano_regression_report.md)
与 [A/B 示例](docs/benchmarks/cleanup_ab_piano_256s_example.json)。
第三阶段验证的范围、修复项、测试结果与残余风险见
[第三阶段验证报告](docs/third_stage_validation.md)。`ab` 默认拒绝覆盖已有输出，
确认复用同一目录时需显式添加 `--overwrite`。

**第四阶段第一项新增（只做诊断，不改识别/清理/评估基线）**：针对真实钢琴
Note Recall 约 0.406 的问题，新增一对一的漏音诊断、漏检分类、逐音符音频 RMS、
CQT 基频与 Basic Pitch 激活证据。命令：
`.\.venv\Scripts\python.exe -m transcription_engine piano-recall-diagnostics --output-dir outputs\piano_recall_diagnostics`。
3 段真实 MAESTRO/ASAP 夹具的诊断结果为 3054 参考 / 1272 正确 / 1782 漏检 /
98 多余（仅真实组，未与合成混算）；官方 off 宏平均 P/R/F1 仍为
0.92333 / 0.40580 / 0.55261，与第三阶段基线一致。报告与逐音符 JSON 见
[漏音诊断报告](docs/benchmarks/piano_recall_diagnostics_report.md)、
[漏音诊断 JSON](docs/benchmarks/piano_recall_diagnostics.json)。窗口外最近帧只作
`fallback` 人工诊断、不参与激活阈值（无有效帧时为 `unavailable`）；只读候选追踪
确认 35 条有解码候选但漏检的记录中，24 条在 `result.notes` 前消失、11 条仍在
`result.notes` 但最终起音误差超出 50 ms 匹配容差。off/light/medium 基线未变。

> 已测真实数据只有两段 GuitarSet 木吉他（solo/comp），不是商业多乐器混音；
> 合成标注基准很高，但真实 comp 的音符 F1 为 0.772、Beat F1 为 0.536。
> 没有旧版基线对比，不声称“比旧版更准”；自动结果仍需人工校对。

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
.\.venv\Scripts\python.exe -m pip install -r requirements_transcription.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

登录 Hugging Face（只需一次）：

```powershell
uvx hf auth login
```

### PyCharm

把项目解释器设为 `.venv\Scripts\python.exe`，不要用普通 Python Run 直接运行 `app.py`。若报 `ModuleNotFoundError: No module named 'streamlit'`，说明解释器选错了，用同一个解释器执行上面的 pip 命令。

### 使用流程

1. 在第一个标签页「✨ 新版多声部引擎（独立）」上传音频，设置识别模式、多声部、节拍/量化等并运行；也可切到「🎧 旧版 MuScriptor」沿用旧流程（建议 30～60 秒片段，默认 `medium`）。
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
| `app.py` | 四个标签页的 Streamlit 界面（新版、旧版、质量检测、六线谱）与流程 |
| `ui_new_engine.py` | 新版独立引擎标签页的配置、阶段进度与结果下载 |
| `transcription_engine/` | 独立多声部引擎、模型管理、CLI、评估与自动测试 |
| `tools/` | 基准与真实 GuitarSet 小夹具下载工具 |
| `models/` | 统一模型缓存（含官方 Basic Pitch ONNX 及许可文件） |
| `benchmark_data/guitarset/` | CC BY 4.0 的真实 GuitarSet 小夹具与标注 |
| `benchmark_data/piano/` | 钢琴专项数据：10 类合成标准 MIDI 标注（`synthetic/`）与 3 段 CC BY-NC-SA 4.0 真实 MAESTRO/ASAP 夹具（`real/`），分组不混算 |
| `docs/transcription_engine.md` | 新引擎架构、运行、结果与已知限制 |
| `docs/benchmarks/` | 合成/真实标注基准、误识别清理回归、钢琴专项回归与 A/B 示例报告 |
| `quality_analysis.py` | MIDI 质量诊断与音频辅助分析 |
| `guitar_tab.py` | MIDI / MusicXML 转吉他六线谱 |
| `render_wav.py` | 加法合成渲染器（研究脚本共用） |
| `ensure_beat_this.py` | beat_this 权重校验与续传下载 |
| `install.ps1` | 依赖安装 |
| `start.bat` / `一键启动.bat` / `pycharm_setup_and_run.bat` | 启动脚本 |
| `requirements.txt` / `requirements_v1_2_additions.txt` | Python 依赖 |
| `outputs/` | 本地结果（不入库） |
| `research/` | 节奏 / 旋律 / 混合版实验脚本（不参与主程序运行） |
| `data/` | 音频缓存与 MIDI / WAV 素材（整个目录不入库） |
| `docs/` | 各版本说明与设计文档 |

`research/` 按阶段再分三层，脚本之间不互相依赖，只依赖项目根目录的
`render_wav.py` 和 `data/` 里的音频缓存：

| 子目录 | 内容 |
| --- | --- |
| `research/v3_rhythm/` | v3 节奏修正：起音包络与 MIDI 网格的互相关对齐 |
| `research/v4_melody/` | v4 旋律重识别：分槽读谱、色度定位 |
| `research/v7_hybrid/` | v5→v7 逐音判定与混合版构建 |

这些脚本里所有路径都由 `__file__` 推导（`_PROJ` / `_DATA` / `_MIDI`），
整个项目目录可以任意移动或改名，不需要改代码。

### 已知限制

- 质量检测是启发式诊断，不是音高准确率；没有人工标注的 Ground Truth MIDI 就无法计算真实准确率。
- 音频起音检测可能把伴奏变化、和弦变化或泛音当作起音候选，只提示，不改写 MIDI。
- TAB 指法是启发式优化，复杂和弦、跨声部和演奏习惯仍需人工复核。
- 扫描版 PDF、图片不能直接识谱；请先转成 MusicXML 或用 MIDI 输入。
- 五线谱输出需要 MuseScore 4；未安装时保持关闭，转录仍输出 MIDI。特殊路径可设 `MUSCRIPTOR_MUSESCORE` 指向 `MuseScore4.exe`。
- 保留原始绝对音高，不自动移调或强制 A4=440Hz；不自动融合不同模型的音符。
- 新版引擎的主要限制见 [docs/transcription_engine.md](docs/transcription_engine.md)：
  Basic Pitch 官方更擅长单乐器混音；声部归属不是分轨真值；真实吉他的节拍
  与和弦召回仍有限；本机只验证了 CPU ONNX 路径与 CUDA 回退提示，未跑通真实
  CUDA 推理；未在商业密集多声部混音上做准确率验收。

### 版本记录

- **2.0.0-alpha.1（第三阶段清理 A/B 验证与钢琴专项回归）**：新增单次识别的
  off/light/medium A/B 统计、独立变体 MIDI、同音色三份 MIDI 试听渲染、被过滤音符
  局部源音频切片与 UI/CLI 入口；新增 10 类合成钢琴（标准 MIDI 标注）与 3 段真实
  MAESTRO/ASAP 钢琴录音回归（合成/真实分开报告，不混算）；新增缺音频证据时保留并
  标记 `suspect_*` 的安全门。默认 `cleanup_mode=light`、阈值、节拍/量化/清理规则与
  `cleanup_report.json` 格式不变；141 项自动测试全部通过。真实组实测默认 `light`
  仍误删 1 个已匹配极短弱起音、`medium` 误删 3 个（详见报告已知局限），未改基线。
- **2.0.0-alpha.1（第三阶段验证）**：补齐 A/B 产物不覆盖/硬链接保护、真实不变量的
  实测与失败即停、变体 MIDI 回读校验、CC64 踏板的同音色试听、UI 全量 ZIP 收录
  `ab/`、钢琴夹具哈希校验与真实配置/splits 标注，并修正快速起音/同时起音的参考
  统计口径；新增回归与证据文档。全量 **154 passed**，未改清理规则与默认配置。
- **v1.2.1（core）**：只保留音频转 MIDI、质量检测、吉他六线谱三个页面；移除双 MIDI 对照、局部对齐与重扒。源码通过语法编译；构建环境没有 Streamlit，未做 Windows 端到端实测。
- **2.0.0-alpha.1（第二阶段误识别清理优化）**：新增可选误识别清理强度
  关闭/轻度/中度（默认轻度），结合置信度、CQT 基频能量、起音激活与声部连续性
  保守诊断，疑似音符加 `suspect_*` 标记，原始 `raw.mid` 与节奏不变，清理版
  `cleaned.mid` 单独导出；报告清理前后数量与逐音过滤原因。114 项测试通过；
  13 个标注回归用例召回率变化 0。
- **2.0.0-alpha.1（独立引擎新增）**：新增 `transcription_engine/` 独立流水线与
  Streamlit 新版标签页；旧版 `app.py` MuScriptor 路径、质量检测、六线谱保留；
  105 项自动测试通过；合成 11 用例 Note F1 均值 0.990（高精度）/0.839（快速）；
  真实 GuitarSet solo/comp Note F1 0.878/0.772（不是商业混音验收，不与旧版比较）。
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
.\.venv\Scripts\python.exe -m pip install -r requirements_transcription.txt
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
| `ui_new_engine.py` | New independent-engine tab (config, live progress, downloads) |
| `transcription_engine/` | Independent engine, model manager, CLI, evaluation and tests |
| `docs/transcription_engine.md` | New-engine design, commands, measured results and limits |
| `quality_analysis.py` | MIDI diagnostics and audio-assisted analysis |
| `guitar_tab.py` | MIDI / MusicXML to guitar TAB |
| `render_wav.py` | Additive synthesis renderer shared by the research scripts |
| `ensure_beat_this.py` | Checkpoint verification and resumable download |
| `install.ps1`, `*.bat` | Install and launch helpers |
| `requirements*.txt` | Python dependencies |
| `outputs/` | Generated results (local only) |
| `research/` | Rhythm / melody / hybrid experiments, not used by the app |
| `data/` | Audio caches and MIDI / WAV material (whole directory local only) |
| `docs/` | Per-version notes and design documents |

`research/` is split by stage; the scripts are independent one-offs that only
depend on the root `render_wav.py` and the caches in `data/`:

| Subdirectory | Contents |
| --- | --- |
| `research/v3_rhythm/` | v3 rhythm repair: cross-correlating the onset envelope against the MIDI grid |
| `research/v4_melody/` | v4 melody re-identification: slot-by-slot reading, chroma localisation |
| `research/v7_hybrid/` | v5→v7 per-note arbitration and hybrid build |

Every path in these scripts is derived from `__file__` (`_PROJ` / `_DATA` /
`_MIDI`), so the project folder can be moved or renamed without editing code.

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
