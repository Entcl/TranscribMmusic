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
  → note_cleanup（可选误识别清理；只产生独立清理副本；默认轻度）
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

### 1.6 第二阶段：保守误识别清理（独立清理版）

这一阶段不重写识别架构、不更换 Basic Pitch ONNX 模型、也不改节拍/量化逻辑；
它只在声部归属之后对**已识别音符**做保守诊断，并且**不提高全局置信度阈值**。
`note_cleanup.py` 对每个音符综合以下证据（CQT 基频能量与起音强度作为辅助）：

1. **低置信度孤立音符**：置信度接近当前阈值、同音高附近无重叠/延续，且起音激活低、CQT 基频相对能量弱。长音只要 CQT 基频能量有支持就只标记、不删除。
2. **缺少基频支持的泛音**：与同时发声的下方音构成 2–6 次谐波，现有泛音过滤后仍处于临界能量比、无独立基频能量上升；只有同时满足弱起音/低置信度或极短时才会被清理。真实八度/和音与独立基频上升的重击音会保留。
3. **极短且缺少明显起音的异常音符**：时长接近最短音符限制、音高专属 onset 激活弱、CQT 基频支持不足或为 `frame_only`。真实快速十六分音符、装饰音有明确起音时保留。
4. **同一声部内连续性异常但缺少音频证据的音符**：该音在同一声部前后音之间形成大跨度离群跳进，同时置信度/起音/基频能量证据不足。具有明确音频证据的跳进/切分音保留。

清理强度由 `CleanupMode` 控制：

| 强度 | 行为 |
| --- | --- |
| `off` / 关闭 | 完全不动，不生成清理文件；诊断中的清理前/后数量相同 |
| `light` / 轻度（默认） | 仅在多个信号同时成立时过滤（典型为极短、低置信度、弱起音、弱基频支持或临界泛音）；其余疑似音符只加标记 |
| `medium` / 中度 | 在轻度基础上纳入更多弱证据组合（例如略长的 `frame_only` 弱音、临界泛音链）；仍要求多项证据同时成立 |

每个疑似音符都会得到诊断标记（`suspect_low_confidence_isolated`、
`suspect_overtone_weak_fundamental`、`suspect_short_no_onset`、
`suspect_continuity_gap`）：**保留下来的疑似音符只在清理版音符列表的 `flags`
中加标记，不删除**；被过滤的音符记录在 `cleanup_report.json` 的
`filtered_notes`，逐条包含 `pitch`、`start`、`end`、`confidence`、`voice`、
`codes`、`reason` 和完整证据数值。清理前/后数量同时写入清理报告、诊断、
`result.json`、CLI 输出和界面。

保证：

- `raw.mid`、`notes_raw.json`、`notes_raw.csv`、`result.notes` 与未启用清理时完全一致；原始节奏、Tempo Map、量化行为均不修改。
- 清理结果只写入单独的 `cleaned.mid`、`notes_cleaned.json`、`notes_cleaned.csv`、`cleanup_report.json`，清理版音符的起止时间/音高/声部与原始音符完全一致（只可能追加 `suspect_*` 诊断标记）。
- 清理版 MIDI 同样重新回读验证，验证不通过不会假装成功。

### 1.7 第三阶段：清理 A/B 验证与钢琴专项回归

第三阶段不重写识别架构、不替换 Basic Pitch ONNX、不改节拍/量化/全局置信度阈值，
也不修改 `CleanupMode: off/light/medium` 的默认配置与第二阶段清理判定公式。
新增的是验证、试听与回归能力：

- **单次识别、同一证据生成 A/B**：`pipeline` 在内存中保留本次识别的只读证据引用
  （原始音符、CQT 基频能量网格、音高专属 onset 激活网格、独立 onset 分析），
  不写入 `result.json`。`ab_compare.compute_cleanup_variants` 用完全相同的证据分别
  调用现有 `cleanup_notes(off/light/medium)`，因此不是重新识别三次，也不会改变
  `raw.mid`、`notes_raw.json`、原始节拍或量化结果。`off` 即原始结果。
- **A/B 对比统计**：`summarize_notes` / `build_comparison` 输出三种模式的音符数、
  声部数、音域（MIDI 最小/最大及音名、半音跨度）、音符时长分布（min/mean/median/
  max、P10/P25/P75/P90、固定分箱直方图）以及相对原始的变化量；被过滤音符逐条列出
  音高/MIDI 音名、起止秒与相对曲长位置、置信度、声部、过滤代码 `codes`、`reason`、
  证据数值与对应局部试听片段 `audition_clip`。
- **不覆盖原始 MIDI 的三份结果**：`generate_cleanup_ab` 写入独立目录（默认
  `ab/`）：`raw_off.mid` 是原始 `raw.mid` 的逐字节副本，`cleaned_light.mid` 与
  `cleaned_medium.mid` 由现有 `export_midi` 使用同一条节拍网格/EOT Tempo Map 另存；
  对受保护原始路径（含硬链接）或已存在文件默认拒绝覆盖（`FileExistsError`/
  `ValueError`），包括 `ab_report.json`，且写 `raw_off.mid` 使用临时文件原子替换；
  三个变体 MIDI 写出后均执行 `validate_midi` 回读校验，失败不会假报成功。
  `run_cleanup_ab`/CLI 默认拒绝复用非空的 `base/` 或 `ab/`，确认复用需显式
  `--overwrite`；`ab_report.json` 的 `raw_equals_off` 与 `safety` 不变量由音符
  多重集合、共享 beat grid 和原始 MIDI 哈希实际测量，任一不成立即停止生成。
- **同一音源渲染三份 MIDI 试听**：`midi_io.read_midi_file` 从实际导出的三个 MIDI
  回读音符（支持多轨、变 tempo、CC64；type 2 的独立时间线明确拒绝），
  `apply_sustain_pedal` 按 MIDI 通道把已松键但仍在踩踏板区间内的音延长到抬踏板，
  `render_variants_to_wav` 使用同一个确定性
  钢琴加性音色（`synthetic.render_notes` 的 piano preset）和同一时长/采样率渲染
  `rendered_off/light/medium.wav`；三份时长、采样率与渲染器一致，被过滤音符不同的
  版本音频确实不同。
- **被过滤音符局部音频试听**：`extract_filtered_clips` 读取原始音源一次，对每个
  被过滤音符截取 `[start-0.20 s, end+0.25 s]` 的源音频窗口（边界自动裁剪、5 ms
  淡入淡出、不修改源文件）保存为 `clips/<mode>_<idx>_p<pitch>_<time>s.wav`；
  CLI 与 Streamlit 新版标签页均可看到时间/音高/过滤原因并播放/下载这些局部片段。
- **入口**：
  - 命令行：`python -m transcription_engine ab <音频> --output-dir <目录>`
    （沿用 transcribe 的 `--mode/--cleanup/--threshold/...` 选项；原始输出在
    `base/`，A/B 产物在 `ab/`；复用同一目录需显式 `--overwrite`）。
  - Streamlit：新版独立引擎结果区新增“清理结果 A/B 验证（原始 / light / medium）”
    表格、三份渲染试听播放器、各模式被过滤音符明细与逐音局部源音频播放器；首次
    渲染后缓存在会话状态，报告可下载为 `ab_report.json`。
  - 示例（现有 256 s 钢琴上传，高精度默认阈值 0.50、未量化）：`off` 637 音符 /
    4 声部 / 音域 F2–C6（41–84）；`light` 636（过滤 1 个 101.022–101.092 s 的
    D4、置信度 0.514 的孤立短 `frame_only` 音，11 个疑似保留）；`medium` 633
    （过滤 4 个：F3@58.003 s、D4@101.022 s、G2@230.463 s 三个短弱音与
    C5@249.812 s 一个临界泛音，8 个疑似保留）。完整统计、直方图与逐音证据见
    [A/B 示例](benchmarks/cleanup_ab_piano_256s_example.json)。

#### 1.7.1 钢琴专项测试集与报告

`transcription_engine/piano_suite.py` 建立两组**严格分开**的带标准 MIDI 标注数据：

1. **合成钢琴 10 类**（`benchmark_data/piano/synthetic/`，确定性加性谐波钢琴合成，
   精确构造标签并写出标准 type-1 MIDI 标注 + JSON 标签）：单音旋律、多音和弦（含
   四五音及转位/七和弦）、分解和弦、四声部密集复调、弱音（velocity 32–36 交替）、
   快速装饰音（60–65 ms 倚音/回音/颤音，14 个）、延音踏板（CC64 127/0 共 8 事件，
   声音延长到抬踏板而标注保留键释放时长）、长音与相邻音重叠（长低音/内声部 +
   相邻旋律音重叠约 0.10 s）、强弱变化（velocity 26→118→32）、不规则节奏
   （0.35–0.61 s 非等距拍点 + 0.37 比例切分内声部）。
  2. **真实钢琴录音 3 段**（`benchmark_data/piano/real/`）：MAESTRO v3.0.0 真实独奏
  钢琴音频（Liszt《超技练习曲 No.1 Preludio》、Chopin《Op.10 No.2》、
  Schubert《Moment musical No.3》），ASAP performance MIDI 标注（含 CC64 踏板）
  与 ASAP 人工 `performance_beats` 拍点；只做单声道混合与 22050 Hz PCM16 重采样，
  不裁剪/不平移。许可为 **CC BY-NC-SA 4.0**（仅作非商业研究/测试夹具，原始成员与
   SHA256 见 `benchmark_data/piano/real/manifest.json` 和 README）。这 3 段来自
  MAESTRO `train` 1 段、`validation` 2 段，**不是独立的 held-out test split**；
  加载时会实际核验音频/MIDI 的 SHA256 与字节数，不匹配即失败，报告中也会写出
  实际配置、用例数和 splits。

每个用例/夹具只识别一次，用同一证据计算 `off/light/medium`。除音符
P/R/F1（精确 MIDI 音高 + onset ≤50 ms 一对一）、Onset/Offset 平均绝对误差（ms）和
Beat F1（±70 ms 一对一；合成对照构造拍点，真实对照 ASAP 人工拍点）外，还逐音检查
并写入报告：清理删除了多少已匹配真实音符（列出音高/时间/原因/代码）、删除了多少
未匹配额外音符、弱音/装饰音/和弦内真实音被删数、声部数与各声部计数变化、是否存在
整声部消失、保留音符的 pitch/start/end/velocity/voice 是否与原始逐一相等、Beat F1
是否变化。**报告分“合成钢琴测试集”和“真实钢琴录音测试”两章独立汇总，不计算也
不报告混合平均成绩。**

本地最终运行结果（2026-12-21，高精度 Basic Pitch ONNX CPU，默认 0.50/50 ms，
完整逐用例表格与 JSON 见 [钢琴专项回归报告](benchmarks/piano_regression_report.md)、
[合成结果](benchmarks/piano_synthetic_results.json)、
[真实结果](benchmarks/piano_real_results.json)）：

| 数据组（各自内部均值，不混算） | 模式 | Precision | Recall | F1 | Onset MAE ms | Offset MAE ms | Beat F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 合成 10 类 | off | 0.986 | 0.979 | 0.982 | 7.8 | 74.9 | 0.843 |
| 合成 10 类 | light（默认） | 0.986 | 0.979 | 0.982 | 7.8 | 74.9 | 0.843 |
| 合成 10 类 | medium | 0.986 | 0.979 | 0.982 | 7.8 | 74.9 | 0.843 |
| 真实 3 段（MAESTRO/ASAP） | off | 0.923 | 0.406 | 0.553 | 7.7 | 131.2 | 0.619 |
| 真实 3 段（MAESTRO/ASAP） | light（默认） | 0.926 | 0.405 | 0.553 | 7.7 | 131.1 | 0.619 |
| 真实 3 段（MAESTRO/ASAP） | medium | 0.934 | 0.405 | 0.553 | 7.7 | 130.9 | 0.619 |

安全性实测与局限：

- 合成 10 类中，`light`/`medium` 均过滤 0 个音符（3 个疑似保留），6 个弱音、14 个
  装饰音、8 个和弦组全部被识别后完整保留；弱音/装饰音/和弦/长音重叠/不规则节奏的
  Precision=Recall=F1=1.000。`sustain_pedal` F1=0.867、Offset MAE≈550.6 ms 反映
  踏板下声音持续到抬踏板而 MIDI 标注是键释放；`dense_polyphony` 有 3 个额外检测
  （F1=0.955）；`fast_ornaments`、`block_chords`、`irregular_rhythm` 的 Beat F1 分别
  为 0.235/0.692/0.500，是现有节拍跟踪基线在颤音/和弦重复起音/非等距拍点上的真实
  弱点，本阶段未改节拍算法。
- 真实 3 段中，`light` 过滤 4 个检测（3 个额外 + **1 个已匹配真实音符**：
  Schubert G#4@23.638 s，0.058 s 的极短弱起音；Recall 0.5764→0.5755），`medium`
  过滤 16 个（13 个额外 + **3 个已匹配真实音符**：Liszt E3@33.228 s，Schubert 前述
  G#4 与 G#4@33.981 s 临界泛音；中度和弦内真实音被删 2 个）。弱音(≤40)被删 0 个。
  这是对冻结的第二阶段规则如实量化的误删风险；本阶段**没有修改任何清理阈值或判定
  公式**，真实自动清理结果仍必须人工复核。所有保留音符的起止时间、音高、力度、
  声部与原始完全一致，三模式 Beat F1 完全相同。
- **证据不足安全门**：`cleanup_notes` 新增 fail-closed 检查：仅当 CQT 基频能量网格
  与音高专属 onset 激活网格同时存在、非空、形状为 `[frames, 88]` 且全为有限值时，
  才应用现有 off/light/medium 判定公式；任一缺失/无效时一律保留原音符，仅追加
  `suspect_*` 诊断标记并计入 `cleanup_report.json` 的 `marked_notes`。正常流水线
  始终提供两套网格，因此现有阈值、规则、报告格式和 256 s 钢琴示例的清理数量
  （637→636/633）均保持不变。`cleanup_report.json` 字段与默认 `cleanup_mode=light`
  未改。

### 1.8 第四阶段第一项：真实钢琴漏音诊断

本阶段只新增诊断能力，**不修改** Basic Pitch ONNX/权重、全局置信度阈值、起音与
节拍算法、`CleanupMode` 公式/默认值、原始 MIDI/真实数据集，也不改官方评估匹配。
`off/light/medium` 的识别和清理行为完全沿用前阶段。

- **模块与入口**：`transcription_engine/piano_recall_diagnostics.py` 复用
  `evaluation._matched_pairs` 的官方一对一匹配（同 MIDI 音高、|onset 误差| ≤50 ms，
  最大基数、最小代价指派）得到 `正确 / 漏检 / 多余`；单测覆盖“一估计最多一参考”
  和 `正确+漏检=参考`、`正确+多余=检出` 的恒等式。音高错配候选（同起音窗口不同
  音高）与起音偏差候选（同音高、50–250 ms）仅作为**未使用音符之间的一对一假设**，
  不参与任何官方 P/R/F1。命令行：
  `python -m transcription_engine piano-recall-diagnostics --output-dir outputs\piano_recall_diagnostics`。
- **分类与证据**：对每个漏检参考音符记录 `start/end/duration/pitch/velocity/
  voice/pitch_region/chord_position`，并给出可重叠的多标签和互斥主分类（弱音
  velocity≤40、快速装饰音/短音 ≤80 ms、和弦内声部、同时起音簇 ≥4 音、长音≥0.5 s
  或与另一参考音重叠≥0.05 s、其他）；音区（低音≤47、中音48–71、高音≥72）是独立
  分层。每个漏检还写入局部音频 RMS（预处理 22050 Hz 单声道、起音到
  min(结束, 起音+0.15 s)）、已有 CQT 基频能量网格的峰值/均值、Basic Pitch 音符/
  onset 激活峰值与达到 frame 阈值的帧数，以及同一激活/配置下 `decode_note_events`
  重放得到的解码候选。窗口边界包含端点；只有窗口内实际采样的帧进入峰值/均值、
  阈值状态和分层。窗口内无帧时，最近帧数值仅保留在 `*_window_fallback` 供人工诊断，
  对应阈值状态为 `unavailable`，不再把窗口外高激活判为有激活或无激活；汇总另列
  有效窗口、fallback 窗口和不可用窗口。`pipeline.cleanup_evidence` 新增仅供诊断
  读取的内存数组 `pitch_note_activations` 与候选阶段快照，不写入 `result.json`，
  不改变任何识别/清理输出。
- **候选阶段追踪**：为每个解码候选保留一对一索引，只读记录 validation、onset snap、
  时长过滤、两次同音高清理、泛音过滤、单声部限制、融合输出、声部归属到
  `result.notes` 的阶段；被合并/过滤的候选记录阶段、处置和关联候选，无法从快照
  确定分支时保留 `unknown`。追踪终点是官方评估的 `result.notes`，cleanup 副本、
  量化与 MIDI 导出均不计为损失阶段；追踪快照不改变音符输出。
- **真实组诊断结果（2026-12-22，3 段真实 MAESTRO/ASAP 夹具，仅真实组、未混入合成）**：
  3054 个参考音符、1370 个原始检出；一对一正确 1272、漏检 1782、多余 98。
  off 宏平均 P/R/F1 = 0.92333 / 0.40580 / 0.55261，与已提交基线一致（差值 0）。
  多标签漏检：短音/快速装饰音 1217（68.3%）、和弦内声部 555（31.1%）、
  同时起音密集复调 701（39.3%）、长音/重叠 776（43.5%）、低力度 229（12.9%）。
  分层召回：时值 ≤40 ms 为 22.3%（127/570），velocity≤40 为 23.4%（70/299），
  内声部 26.2% 对最高声部 51.9%，同时起音簇 ≥6 音 16.0%，低音区 32.0% 对高音区
  46.5%。证据层面：1460 条漏检无解码候选且在有效音符窗口内没有任何帧达到 frame
  阈值；另有 7 条没有有效窗口帧，阈值状态为 `unavailable`（其 fallback 数值不参与
  判断）；280 条无解码候选但有效窗口内激活达到阈值；音高错配候选 15 条、起音偏差
  候选 43 条。35 条“有解码候选但漏检”经一对一阶段追踪分为：24 条确实在到达
  `result.notes` 前消失（同音高续音合并 23：第一次清理 14、第二次 9；泛音过滤 1），
  11 条仍存在于 `result.notes` 但最终起音偏差 54.369–79.369 ms、超出官方 50 ms
  匹配容差，不能记为融合/声部丢失。全量 1451 个解码候选有 1370 个到达
  `result.notes`、81 个消失（合并 79、泛音过滤 2），无未知归因。分类是相关描述，
  不能直接写成已确认原因；真实参考 MIDI 全部 channel 0，没有独立人工声部真值。
- **报告与说明**：机器可读逐音符 JSON 见
  [piano_recall_diagnostics.json](benchmarks/piano_recall_diagnostics.json)，中文分析见
  [piano_recall_diagnostics_report.md](benchmarks/piano_recall_diagnostics_report.md)。
  JSON 的 `reference_notes[].status == "missed"` 条目包含每个漏检的时间、MIDI 音高、
  velocity、标注时值、分类、假设和音频/激活证据；`estimated_notes` 列出每个检测
  及其匹配状态。报告第 5 节把“有直接测量证据支持的定位”和“只能待调查”分开。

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

# 第四阶段真实钢琴漏音诊断（输出 JSON + Markdown；只读诊断，不改识别/清理基线）
.\.venv\Scripts\python.exe -m transcription_engine piano-recall-diagnostics `
  --output-dir outputs\piano_recall_diagnostics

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
| 误识别清理 | 关闭 / 轻度 / 中度 | 默认轻度；只生成独立清理版，不改 raw MIDI；CLI `--cleanup` |
| 节奏网格 | 自动 / 1/4 / 1/8 / 1/16 / 三连音 | 自动不会无依据地强制量化 |
| 音高阈值 | 0.20–0.95 | 神经模式默认 0.50；快速模式建议 0.20–0.30 |
| 最短音符 | ≥20 ms | 默认 50 ms，过滤过短候选 |
| 声部数 | 自动 / 手动 1–16（UI 1–8） | 手动不足时不去掉音符，只标重叠冲突 |

## 4. 输出

每次运行在输出目录写入：

- `raw.mid`：未经清理、未经量化的原始秒时间 MIDI（始终存在）。
- `cleaned.mid`：误识别清理版未量化 MIDI；仅当清理强度不是 `off` 时存在，与 `raw.mid` 使用同一节拍/Tempo Map，只少掉被过滤音符。
- `cleanup_report.json`：清理前/后音符数量、过滤与标记原因统计、`filtered_notes`（每个被过滤音符的音高、起止时间、置信度、声部、过滤代码/原因和证据数值）、`marked_notes`（疑似但保留）。
- `notes_cleaned.json` / `notes_cleaned.csv`：清理版音符；保留原时间，疑似但保留的音符带 `suspect_*` 诊断标记。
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
11 个合成标注场景、2 个真实 GuitarSet 夹具、CLI 与 AppTest 加载；
  第三阶段新增 MIDI 回读（多轨/变速 tempo/CC64/type 2 拒绝）、清理 A/B 统计/
  不变量实测/变体 MIDI 回读/渲染确定性/踏板延音试听/局部切片/不覆盖与硬链接保护、
  缺音频证据保留并标记的安全门、CLI `ab` 的 `--overwrite`、UI A/B 面板与含 A/B
  的全量 ZIP，以及钢琴 10 类合成 + 3 段真实 MAESTRO/ASAP 回归闸门、夹具哈希校验、
  真实 splits 标注和证据文档一致性测试。
  第四阶段新增漏音诊断的一对一匹配/计数恒等式/分类合计/证据窗口（含短音、
  无窗口帧、边界、fallback 与 `unavailable` 汇总）/候选阶段追踪/已提交诊断证据
  一致性测试。最终本地运行结果：**172 passed**（2026-12-22，`pytest -q` 全量，
  含 model、benchmark、real_audio 标记；合并后 main 原有 159 项全部通过，另新增
  13 项诊断测试）。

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

### 5.2.1 误识别清理回归（2026-12-21，当前代码）

在 11 个合成场景 + 2 个真实 GuitarSet 夹具上分别以
`cleanup_mode=off / light / medium` 运行完整流水线，再用**清理后的音符**
重新计算指标（节拍完全来自未改动的节拍网格）：

| 模式 | 合成音符召回均值 | 合成 P 均值 | 合成 F1 均值 | GuitarSet solo P / R / F1 | GuitarSet comp P / R / F1 | 被过滤总数（标注集） |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| `off` | 0.9959 | 0.9849 | 0.9902 | 0.847 / 0.911 / 0.878 | 0.905 / 0.673 / 0.772 | 0 |
| `light`（默认） | 0.9959 | 0.9849 | 0.9902 | 0.857 / 0.911 / 0.883 | 0.905 / 0.673 / 0.772 | 1（仅 1 个无标注额外音符） |
| `medium` | 0.9959 | 1.0000 | 0.9979 | 0.857 / 0.911 / 0.883 | 0.905 / 0.673 / 0.772 | 5（全部为无标注额外音符） |

- **召回率变化为 0**：轻度和中度在 13 个标注用例上都没有删掉任何与标注匹配的音符；节拍 F1 与 onset 误差也与关闭清理时完全一致。
- 轻度默认只过滤了 GuitarSet solo 的 1 个无标注多余短音；中度额外清理了合成 `polyphonic_counterpoint` 2 个、`reverb_sustain` 1 个、`mixed_instruments` 1 个无标注额外音符，精度因此提高。
- 保留的疑似但证据不足音符只加 `suspect_*` 标记（不删除）；例如合成场景里真实弱音/和弦音也会被标记，但指标不受影响。
- 现有 256 s 钢琴测试音频（637 个检测音符）：`light` 清理前 637 → 清理后 636（过滤 1 个 0.070 s、置信度 0.514 的孤立即短 `frame_only` 音；11 个疑似保留），`medium` 清理前 637 → 清理后 633（过滤 4 个，8 个疑似保留）；`raw.mid`、原始音符 JSON 与节拍完全不变。
- 详细逐用例指标见 [清理回归报告](benchmarks/cleanup_regression_report.md) 与两个 JSON 结果文件。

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
11. **钢琴真实夹具不是独立留出集**：3 段真实录音来自 MAESTRO `train`/`validation`
    （1 段 train、2 段 validation），只用于可复现回归；默认 `light` 仍会删除 1 个
    已匹配真实音符、`medium` 删除 3 个，这是第二阶段冻结规则的已知风险，尚未改
    阈值。详见 [第三阶段验证报告](third_stage_validation.md)。

可继续做的工作：更丰富的真实多乐器数据（许可允许的）、声部/乐器专用模型、
音源分离可选 adapter、Downbeat/拍号训练模型、流式长音频与更精确的尾音/力度
建模、以及真正的 CUDA 端到端基准。
