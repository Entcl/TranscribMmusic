# 独立多声部自动扒谱引擎（transcription_engine 2.0.0-alpha.1）

这是一套与旧版 MuScriptor 调用链分开的扒谱实现。旧代码与旧页面保留；新引擎在
`transcription_engine/`，Streamlit 中的第一个标签页是 `✨ 新版多声部引擎（独立）`，
第二个标签页是 `🎧 旧版 MuScriptor`。切换标签页即可在新旧引擎间切换。

> 重要边界：自动扒谱是概率推断，不是乐谱真值。请用未量化 MIDI 对照原音频复核。
> “合成标注结果高”不等于“真实商业混音也高”；真实音频结果见下文。

## 1. 架构与模块

```text
音频
  → audio_loader（SoundFile，失败才回退 FFmpeg；不改时间零点）
  → preprocessing（重采样到 22050 Hz、30 Hz 高通、去直流、峰值归一化、不裁静音）
  → separation（可选 HPSS 谐波/瞬态分解；不是分轨）
  → pitch_detection / polyphonic_analysis（88 音高 × 帧，多音高）
  → note_detection（逐音高 onset 解码 + 允许 frame-only 的弱起音恢复）
  → onset_detection（独立于音高的线性幅度谱通量）
  → beat_tracking（局部自相关 + Viterbi 速度曲线 + DP 拍点 + Tempo Map）
  → event_fusion（起音对齐、同音重复/延续合并、时长过滤、泛音核验）
  → voice_assignment（重叠、音高/运动连续性、空隙、频谱质心音色代价）
  → quantization（可选；只产生副本；保留 raw 时间）
  → midi_export（mido，type-1，Tempo Map，每声部独立 track/channel）
  → midi_validation（重新读取并核对防丢失、note_on/off、tick/秒匹配）
```

各阶段输入/输出与错误类型在 `transcription_engine/errors.py` 中定义；流水线在
`pipeline.py` 中逐阶段记录耗时、警告和进度。

### 1.1 多音高不是单音 f0

- **高精度模式**：Spotify Basic Pitch ICASSP-2022 NMP 的官方 ONNX 权重。
  模型输出每个帧的 88 个 `note` / `onset` 激活，不选“置信度最高的一个音”。
  模型输入严格为 22050 Hz 单声道；按官方 43,844 采样（约 1.988 s）窗口、
  30 个输出帧重叠分块，**不会把所有窗口一起放进显存**。重叠帧在统一采样网格
  上按真实窗口坐标做线性重采样后取平均（避免把每个窗口整体四舍五入到整数帧
  所导致的 ≤5.8 ms 偏移）；时间轴按真实 256 采样步长（86.1328125 Hz）重建，而不是把 86 当作
  整数帧率，避免长曲每分钟约 45 ms 的累积偏差。官方限制必须正视：Basic Pitch
  对“单乐器混音”最好，不是多乐器音源分离器。
- **快速模式**：内置 CQT（每半音 3 bin，覆盖 MIDI 21–108）→ 固定谐波字典
  （6 次谐波）的 KL-NMF，带 L1 稀疏项、分块计算，输出同样为每帧 88 个激活。
  这是真正的多音高 NMF，不使用 CREPE/pYIN 等单音 f0。它的精度明显低于神经
  模式，合成基准均值也体现了这一点；不是“只改 UI”的占位功能。
- 未使用 CREPE、pYIN；它们仅出现在算法选型评估中，因为不能直接处理同时和弦。

### 1.2 为什么可以过滤部分泛音

`polyphonic_analysis.find_overtone_suspects` 同时看：

1. 下方音是否仍发声，以及音程是否接近 2/3/4/5/6 次谐波（12-TET 的 3、5、6
   次谐波与整半音有偏差，因此用比例容差，不用严格的 1e-3）；
2. CQT 中候选基频与下方基频的能量比是否低于阈值（约 1.05 / 谐波次数）；
3. 候选若在下方音持续期间开始，是否有独立基频能量上升。真正重新起音的
   八度/和音会保留；持续低音引起的延迟鬼影没有独立上升才会删除。

这仍是能量启发式，**不是**对真实八度的确定性识别。弱的同时八度音可能被误删，
或极高泛音在低音消失后仍保留；诊断 JSON 保留了 kept/removed 的数值理由。

### 1.3 起音、节奏、速度

- `onset_detection` 用线性幅度谱通量的正增量（而非强 log 压缩，后者会让居中
  Hann 窗的预回响提前 30–60 ms 成为假峰），局部中值自适应阈值，抛物线亚帧插值。
  主流程的节拍只使用这个音频包络，不混合音高输出，保持节奏与音高解耦。
- `beat_tracking` 先在未平滑的包络上做自相关估计全局 BPM；随后在 5 s 窗内
  每 0.5 s 构造 BPM 候选分数，用带跳变惩罚的 Viterbi 平滑局部速度，再做允许
  速度变化的 DP 拍点放置。这样可跟随 90→140 BPM 的渐变，同时不会把切分音
  误切成 73.3 BPM 或把三连音选成 180 BPM。
- 自动节拍支持弱起：拍点可以在首音之后再向前外推，但不会凭空补过远的前导拍。
  手动模式按给定 BPM 做相位搜索并构建固定拍网格。
- Tempo Map：稳定速度写单条 `set_tempo`；非稳定速度在轨道中逐拍写变速事件，
  并使用“秒到 tick”的分段仿射映射保留原始秒时间。拍点/速度变化不会靠强制量化
  修饰原始 MIDI。
- 重拍检测是辅助启发式：按低频 (<250 Hz) 起音对比 3/4 拍相位。置信度不足时
  `beats_per_bar` 为 `null`、不写拍号；**不声称有可靠 Downbeat 精度**，
  当前基准也没有单独报告 Downbeat F1。

### 1.4 音符事件融合与声部

- `snap_onsets` 只在 ≤35 ms 内把音头对齐到音频起音，并把结束时间同量平移；
  没有匹配则不改。
- 同音高重复：近起始重复取更强/更长；独立的新起音会在旧音尾截断处保留。
  对相邻 60 ms 内的同音高连续性，用候选起音处基频 CQT 能量是否“再上升”来
  决定是延续合并还是真正重新起音。该步骤专门修复 Basic Pitch 在另一声部进入时
  把长音拆成 2–4 段的现象（例如低音 G2 被拆为 1.20–1.69 + 1.70–2.03）。
- 最短音符时长由用户设置；它们进入诊断计数，不静默删除真实复杂节奏。
- 多声部关闭时，仅按“最高声部/更强置信度”的显式单声部规则保留一条线；这不是
  声部拆分算法，输出会带 `monophonic_selection` 标记。
- 声部归属不是按音高从高到低简单分组。对每个音符，代价包括：与各声部尾音的
  重叠惩罚、音高与基于最近音程预测的偏差、音区、空隙、前 180 ms 频谱质心的
  音色差、运动趋势。时间重叠的同一和弦会被强制分给不同声部（若声部数允许）。
  自动声部数取最大同时发声音符数（上限 16）；手动声部数不足时仍保留全部音符，
  但在诊断中报告 `overlap_violations`。归属接近的次优选择会标
  `voice_ambiguous` 并降低 `voice_confidence`。
- 混音没有分轨真值，声部编号只是聚类后的标签，不是“这条音轨一定属于某歌手/
  小提琴”的结论。

### 1.5 量化与 MIDI

- 安静/自由速度音乐不会自动量化。量化关闭时仅输出 `raw.mid` 与原始 JSON/CSV。
- 量化强度是原位移向目标网格的比例（35% / 65% / 100%），不是把整首曲子套固定
  BPM；网格位置由检测到的可变拍点插值得到。自动网格在 1、2、4、3、6 细分中
  以“平均网格误差 + 0.018×细分”选择最简单解释，支持三连音；也支持用户显式
  选择 1/4、1/8、1/16、三连音。
- 如果量化会让真实短音/装饰音塌缩为 0 时长，该音保留原始时间并加
  `quantization_collapse_skipped`，不会为整齐而删除它。量化音符总有
  `quantized` 标记；`notes_quantized.json` 同时带 `raw_start/raw_end`。
- `midi_export` 使用成熟的 `mido`：type-1，第一轨 Tempo Map，各声部独轨且
  独通道（最多 16 声部），同 tick 的 note-off 先于 note-on，写前禁止负时间，
  空结果也写出合法 MIDI。非稳定速度的 Tempo Map 精确映射回检测秒时间。
- `midi_validation` 重新读回导出文件，检查每个 note_on 有匹配 note_off、
  无悬挂音、无非法时值，并在 12 ms 容差内核对音符数、音高、声部、力度和
  起止秒。回读失败会使流水线报 `MidiValidationError`，不会给出“成功”假象。

## 2. 模型管理

- 统一模型缓存默认是项目根 `models/`；也可设 `TRANSCRIPTION_MODEL_DIR` 或
  `TranscriptionConfig.model_dir`。
- `python -m transcription_engine models list|verify|download` 可查看、校验、下载。
- Basic Pitch ONNX 模型固定在 release `v0.4.0`，230,444 字节，SHA256
  `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`。
  已随仓库放入缓存；缺失时会从 GitHub raw / jsDelivr 下载。
- 下载：`urllib` 流式写 `.part`；带 `Range: bytes=N-` 断点续传；服务器忽略
  Range 时自动从零重下；大小与 SHA256 都校验通过后原子改名为正式文件；有效
  缓存不联网。总超时默认 900 s，最多两轮 URL 尝试，不会无限重试/等待。超时
  会保留 `.part` 供下次继续，并在错误中说明已保留字节数。读取用有界的
  `read1`（每次 socket 操作 ≤5 s）并逐块检查总 deadline，缓慢滴流的服务器
  也不能绕过总超时。
- `onnxruntime-gpu` 可用且 `device=auto/cuda` 时请求 `CUDAExecutionProvider`；
  未安装 GPU provider 时明确警告并回退 CPU；CUDA 会话创建失败/OOM 时重建 CPU
  会话并重试当前批。**本次测试机只安装了 CPU 版 `onnxruntime 1.32.0`**：
  因此真实 CUDA 推理没有在本机跑通，已验证的是 CPU 路径与“请求 CUDA 时明确
  回退”的路径。要实测 CUDA，请按 `requirements_transcription.txt` 换成
  `onnxruntime-gpu` 并确认 CUDA/cuDNN 版本匹配。
- 模型许可：Apache-2.0；副本见 `models/basic_pitch_icassp2022_onnx/`。

## 3. 安装、运行、切换

环境已实测：Windows 11，Python 3.13.18，numpy 2.5.5，scipy 1.18.1，
librosa 1.1.0，onnxruntime 1.32.0，mido 1.3.3，Streamlit 1.67.0。

```powershell
cd D:\SOF\TranscribMmusic
.\.venv\Scripts\python.exe -m pip install -r requirements_transcription.txt

# 独立 CLI（默认高精度；不启动 Streamlit）
.\.venv\Scripts\python.exe -m transcription_engine "input.wav" --output-dir outputs\my_song

# 明确关闭量化，开启手动 BPM 与固定声部数
.\.venv\Scripts\python.exe -m transcription_engine "input.wav" `
  --mode high_accuracy --bpm 120 --voices 3 --quantize off --grid auto

# 快速内置 NMF（不需要模型）
.\.venv\Scripts\python.exe -m transcription_engine "input.wav" `
  --mode fast --threshold 0.2 --output-dir outputs\fast_song

# 统一模型管理
.\.venv\Scripts\python.exe -m transcription_engine models list
.\.venv\Scripts\python.exe -m transcription_engine models verify
.\.venv\Scripts\python.exe -m transcription_engine models download

# Streamlit；第一个标签页是新版，第二个是旧版
.\.venv\Scripts\python.exe -m streamlit run app.py
```

旧版安装流程仍是 `requirements.txt` + `requirements_v1_2_additions.txt` 和
MuScriptor/Beat-This 缓存；新引擎不依赖 MuScriptor 命令或其 Hugging Face
权重。`install.ps1` 已追加安装 `requirements_transcription.txt`。
WAV/FLAC/OGG/MP3 由 libsndfile 读取；M4A 等其他容器需要 FFmpeg 在 PATH 中，
否则报带原因的错误，不会卡住。

### 主要配置

| 配置 | 值 | 说明 |
| --- | --- | --- |
| 识别模式 | `high_accuracy` / `fast` | Basic Pitch ONNX / 内置 CQT 谐波 KL-NMF |
| 多声部识别 | `on/off` | 关闭时仅保留一条线 |
| 音源分离 | `on/off` | 仅 HPSS 谐波/瞬态分解，非 Demucs 分轨 |
| 节拍 | 自动 / 手动 BPM | 自动允许变速与弱起 |
| 量化 | 关闭 / 轻度 / 中度 / 强度 | 默认关闭，始终另存副本 |
| 节奏网格 | 自动 / 1/4 / 1/8 / 1/16 / 三连音 | 自动不会无依据地强制量化 |
| 音高阈值 | 0.20–0.95 | 神经模式默认 0.50；快速模式建议 0.20–0.30 |
| 最短音符 | ≥20 ms | 默认 50 ms，过滤过短候选 |
| 声部数 | 自动 / 手动 1–16（UI 1–8） | 手动不足时不去掉音符，只标重叠冲突 |

## 4. 输出

每次运行在输出目录写入：

- `raw.mid`：未经量化的原始秒时间 MIDI（始终存在）。
- `quantized.mid`：仅当配置请求量化且成功执行时存在。
- `notes_raw.json` / `notes_raw.csv`：统一事件字段
  `pitch,start,end,velocity,voice,confidence` 及来源、标记。
- `notes_quantized.json` / `notes_quantized.csv`：量化副本；JSON 额外保存 raw 时间。
- `beats.csv`；`diagnostics.json`（各阶段耗时、参数、警告、融合/声部细节、
  模型与设备、回读验证、硬件快照）；`result.json`（完整可回放结果）。

复用同一个输出目录时，本引擎会先清理自己已知的旧生成文件名（不删除无关
用户文件），因此上一轮开启量化、这一轮关闭量化不会把旧 `quantized.mid` 留在
结果 ZIP 中。UI 的下载 ZIP 只打包当前 `result.files` 指向的文件。

## 5. 测试与已有证据

### 5.1 自动测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest -q -m "not model and not benchmark and not real_audio"
.\.venv\Scripts\python.exe -m pytest -q -m model
.\.venv\Scripts\python.exe -m pytest -q -m benchmark
.\.venv\Scripts\python.exe -m pytest -q -m real_audio
```

覆盖配置/事件契约、音频读取与重采样、预处理、HPSS、模型下载断点/超时/损坏、
ONNX 多音高后端、CQT-NMF、onset、节拍（含变速/切分/三连音/手动 BPM）、
音符解码、泛音过滤、事件融合、声部归属、量化、MIDI 导出与回读、评估指标、
11 个合成标注场景、2 个真实 GuitarSet 夹具、CLI 与 AppTest 加载。
最终本地运行结果：**105 passed**。

合成场景位于 `transcription_engine/synthetic.py`：单音旋律、钢琴和弦、
低音+右手和弦、三声部复调、快速十六分、切分音、三连音、90→140 BPM 渐快、
长延音/混响、不同乐器混合、弱起。它们是精确标注的加性谐波合成（含混响/噪声
版本），用于功能回归，不是商业录音精度的证明。

### 5.2 本轮结果（2026-12-21，当前代码）

**高精度模式**（Basic Pitch ONNX，音高阈值 0.50，最短 50 ms，未量化，CPU
provider）在 11 个合成场景：

| 指标 | 均值 | 最小–最大 |
| --- | ---: | ---: |
| Note Precision | 0.985 | 0.913–1.000 |
| Note Recall | 0.996 | 0.955–1.000 |
| Note F1 | 0.990 | 0.933–1.000 |
| Pitch frame IoU（音高准确率定义） | 0.922 | 0.844–0.984 |
| Onset 平均绝对误差 | 7.2 ms | 2.6–10.8 ms |
| Offset 平均绝对误差 | 26.2 ms | 5.1–94.7 ms |
| Beat F1（±70 ms） | 0.994 | 0.938–1.000 |

**快速模式**（CQT 谐波 KL-NMF，阈值 0.20，未量化）在同一组 11 个合成场景：
Note F1 均值 **0.839**（范围 0.50–1.00），Beat F1 均值 **0.994**。快速模式
在低音+和弦、混响及混音场景的漏音明显更多，不能把它宣传成与高精度等价。

**真实 GuitarSet 夹具**（32.263 s，真实木吉他，JAMS 人工 note_midi/beat_position，
CC BY 4.0，CPU，未量化）：

| 夹具 | Note P | Note R | Note F1 | 音高帧 IoU | Onset MAE | Offset MAE | Beat F1 | 估计音符 / 标注 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `guitarset_solo` | 0.847 | 0.911 | 0.878 | 0.772 | 19.0 ms | 58.5 ms | 0.641 | 85 / 79 |
| `guitarset_comp`（和弦伴奏） | 0.905 | 0.673 | 0.772 | 0.500 | 17.8 ms | 92.1 ms | 0.536 | 148 / 199 |

完整逐案例表、配置、耗时、硬件和逐音错误样例：
[合成高精度报告](benchmarks/synthetic_high_report.md)、
[合成快速报告](benchmarks/synthetic_fast_report.md)、
[真实 GuitarSet 报告](benchmarks/real_guitarset_report.md)。
指标定义：精确取整 MIDI 音高 + 起始误差 ≤ 50 ms 的一对一匹配；音高帧 IoU
是 10 ms 网格上的活动音高帧交并比。`pitch_accuracy` 采用这个 IoU 定义。
真实吉他结果中的系统性起始偏差约 −16 ms、延音尾音结束偏长，说明仍可继续
改进对齐/衰减建模；不能把高合成分数外推为任意音乐精度。

### 5.3 记录方式

`benchmark_synthetic_cases` 与 `benchmark_guitarset_fixtures` 把模型/版本、
配置、每个用例的 P/R/F1、onset/offset/beat 误差、音符结果文件、阶段耗时、
CPU/内存、nvidia-smi 的系统级显存 Used/Free 前后快照写入 JSON。因为测试机是
RTX 3060 Laptop 6 GB 但装的是 CPU ONNX Runtime，**这些运行的推理 provider 是
CPU，nvidia-smi 的 Used 数字包含系统/其他进程而非本引擎峰值显存**；没有虚构
GPU 峰值记录。要实测 GPU 显存需换 `onnxruntime-gpu` 后重跑。

## 6. 已知限制与未完成项（如实）

1. **真实复杂混音没有验收通过**。已测真实数据只有两段木吉他（solo/comp），
   不是多乐器商业混音。comp 的音符召回 0.673、Beat F1 0.536 明显不足；
   没有真实密集混音标注，也没有旧版引擎基线对比，因此不声称“比旧版更准”。
2. **声部归属是聚类**，不是音源分离真值。乐器/歌手身份、真正轨道数、同音
   重叠的归属仍可能错误；无训练式 timbre/voice 模型。
3. **HPSS 不是 Demucs/真正的音源分离**；启用可能损失瞬态。未集成任何需要
   下载超大权重的分轨模型。
4. **重拍/拍号**只做低频重音启发式，置信度不足时不输出；没有 Downbeat F1
   指标，不保证正确。节拍在真实吉他上会锁到弱起/反拍或换到 3:2 速度级；
   自动局部速度被限制在全局 ±0.55 八度内，极端/分段突变需要手动 BPM 或后续
   切片；没有为任意自由速度音乐提供可靠拍号。
5. **CUDA 实推理未在本机验证**。已实现 provider 选择、回退提示和 OOM 回退，
   但测试机仅 CPU 版 onnxruntime；nvidia-smi 读数不能当作 GPU 推理结果。
6. **泛音/八度是能量启发式**。弱的同时八度、同音色不同声部、强失谐/移调
   乐器、打击乐、人声、鼓、特殊音色都可能误判；模型没有 PA/吉他等专用
   checkpoint。极短音/装饰音和过短的阈值设置会影响结果。
7. **长音频内存边界**：神经推理是按 2 s 窗口分批的，但 CQT、onset/beat 和
   事件表仍是整段 CPU 数组；数小时音频尚未做端到端流式压力测试。未做流式
   UI 播放实时扒谱。
8. **伴奏型声部量化**：自动网格和三连音可以工作，但“节奏网格自动选择”基于
   检测拍点上的 onset 误差，不等价于乐理意义上的节拍/拍号理解；复杂自由速度
   或大量装饰音时应关闭量化或人工校对。量化从不改 raw MIDI/raw JSON。
9. **乐器音色/Program**：MIDI 各声部默认 Acoustic Grand（program 0），未做
   乐器分类；并不妨碍音符/声部/时间保存。
10. **没有真实音频训练/调参集之外泛化结论**；没有声称在真实多声部密集混音
    上达成某个 F1。所有已实现功能均有测试，但“测试通过”只表示行为符合这些
    测试和已知限制，不是对任意输入准确性的保证。

可继续做的工作：更丰富的真实多乐器数据（许可允许的）、声部/乐器专用模型、
音源分离可选 adapter、Downbeat/拍号训练模型、流式长音频与更精确的尾音/力度
建模、以及真正的 CUDA 端到端基准。
