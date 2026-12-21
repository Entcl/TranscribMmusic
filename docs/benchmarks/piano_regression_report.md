# 钢琴专项回归测试报告

- 生成时间：2026-12-21T23:22:57+08:00
- 引擎版本：2.0.0-alpha.1
- 平台：Windows-11-10.0.26300-SP0

> 合成测试与真实钢琴录音严格分组统计，**不混合、不报告跨组合并均值**。
> 指标定义：音符匹配为精确 MIDI 音高且起始绝对误差 ≤ 50 ms 的一对一最大匹配；Onset/Offset Error 为匹配音符的绝对误差均值（ms）；Beat F1 为 ±70 ms 一对一匹配。

## 一、合成钢琴测试集（10 类，确定性合成 + 标准 MIDI 标注）

- 用例数：10；数据来源：确定性加性谐波钢琴合成，标签为构造真值并同步写出标准 MIDI 标注文件。
- **这不是真实录音**；只用于功能回归与清理安全性验证，不能外推到商业录音。

- 实际配置：识别模式=高精度（Basic Pitch ONNX），音高阈值=0.5，最短音符=50 ms，量化=off，声部数=自动，清理默认=light，设备=auto。每个用例只识别一次；off/light/medium 由该次证据重新计算清理变体。

### 1.1 各用例指标（按清理模式分表）

#### 原始 / off（未清理基线）

| 用例 | 标注音符 | 检出音符 | Precision | Recall | F1 | Onset 平均误差 ms | Offset 平均误差 ms | Beat F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单音旋律 (`single_melody`) | 12 | 12 | 1.000 | 1.000 | 1.000 | 9.7 | 7.2 | 1.000 |
| 多音和弦 (`block_chords`) | 30 | 30 | 1.000 | 1.000 | 1.000 | 4.8 | 17.6 | 0.692 |
| 分解和弦 (`arpeggios`) | 32 | 32 | 1.000 | 1.000 | 1.000 | 7.5 | 11.5 | 1.000 |
| 密集复调 (`dense_polyphony`) | 54 | 57 | 0.930 | 0.981 | 0.955 | 6.1 | 74.6 | 1.000 |
| 弱音 (`soft_notes`) | 12 | 12 | 1.000 | 1.000 | 1.000 | 9.7 | 6.6 | 1.000 |
| 快速装饰音 (`fast_ornaments`) | 22 | 22 | 1.000 | 1.000 | 1.000 | 9.6 | 7.6 | 0.235 |
| 延音踏板 (`sustain_pedal`) | 32 | 28 | 0.929 | 0.812 | 0.867 | 3.8 | 550.6 | 1.000 |
| 长音与相邻音重叠 (`long_overlap`) | 15 | 15 | 1.000 | 1.000 | 1.000 | 7.2 | 64.1 | 1.000 |
| 强弱变化 (`dynamics`) | 14 | 14 | 1.000 | 1.000 | 1.000 | 9.8 | 3.3 | 1.000 |
| 不规则节奏 (`irregular_rhythm`) | 23 | 23 | 1.000 | 1.000 | 1.000 | 9.8 | 6.3 | 0.500 |

#### 默认 light（轻度）

| 用例 | 标注音符 | 检出音符 | Precision | Recall | F1 | Onset 平均误差 ms | Offset 平均误差 ms | Beat F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单音旋律 (`single_melody`) | 12 | 12 | 1.000 | 1.000 | 1.000 | 9.7 | 7.2 | 1.000 |
| 多音和弦 (`block_chords`) | 30 | 30 | 1.000 | 1.000 | 1.000 | 4.8 | 17.6 | 0.692 |
| 分解和弦 (`arpeggios`) | 32 | 32 | 1.000 | 1.000 | 1.000 | 7.5 | 11.5 | 1.000 |
| 密集复调 (`dense_polyphony`) | 54 | 57 | 0.930 | 0.981 | 0.955 | 6.1 | 74.6 | 1.000 |
| 弱音 (`soft_notes`) | 12 | 12 | 1.000 | 1.000 | 1.000 | 9.7 | 6.6 | 1.000 |
| 快速装饰音 (`fast_ornaments`) | 22 | 22 | 1.000 | 1.000 | 1.000 | 9.6 | 7.6 | 0.235 |
| 延音踏板 (`sustain_pedal`) | 32 | 28 | 0.929 | 0.812 | 0.867 | 3.8 | 550.6 | 1.000 |
| 长音与相邻音重叠 (`long_overlap`) | 15 | 15 | 1.000 | 1.000 | 1.000 | 7.2 | 64.1 | 1.000 |
| 强弱变化 (`dynamics`) | 14 | 14 | 1.000 | 1.000 | 1.000 | 9.8 | 3.3 | 1.000 |
| 不规则节奏 (`irregular_rhythm`) | 23 | 23 | 1.000 | 1.000 | 1.000 | 9.8 | 6.3 | 0.500 |

#### medium（中度）

| 用例 | 标注音符 | 检出音符 | Precision | Recall | F1 | Onset 平均误差 ms | Offset 平均误差 ms | Beat F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单音旋律 (`single_melody`) | 12 | 12 | 1.000 | 1.000 | 1.000 | 9.7 | 7.2 | 1.000 |
| 多音和弦 (`block_chords`) | 30 | 30 | 1.000 | 1.000 | 1.000 | 4.8 | 17.6 | 0.692 |
| 分解和弦 (`arpeggios`) | 32 | 32 | 1.000 | 1.000 | 1.000 | 7.5 | 11.5 | 1.000 |
| 密集复调 (`dense_polyphony`) | 54 | 57 | 0.930 | 0.981 | 0.955 | 6.1 | 74.6 | 1.000 |
| 弱音 (`soft_notes`) | 12 | 12 | 1.000 | 1.000 | 1.000 | 9.7 | 6.6 | 1.000 |
| 快速装饰音 (`fast_ornaments`) | 22 | 22 | 1.000 | 1.000 | 1.000 | 9.6 | 7.6 | 0.235 |
| 延音踏板 (`sustain_pedal`) | 32 | 28 | 0.929 | 0.812 | 0.867 | 3.8 | 550.6 | 1.000 |
| 长音与相邻音重叠 (`long_overlap`) | 15 | 15 | 1.000 | 1.000 | 1.000 | 7.2 | 64.1 | 1.000 |
| 强弱变化 (`dynamics`) | 14 | 14 | 1.000 | 1.000 | 1.000 | 9.8 | 3.3 | 1.000 |
| 不规则节奏 (`irregular_rhythm`) | 23 | 23 | 1.000 | 1.000 | 1.000 | 9.8 | 6.3 | 0.500 |

### 1.2 合成组汇总（仅合成用例内部平均）

| 清理模式 | Precision 均值 | Recall 均值 | F1 均值 | Onset MAE 均值 ms | Offset MAE 均值 ms | Beat F1 均值 | 过滤总数 | 过滤到已匹配真实音符 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `off` | 0.986 | 0.979 | 0.982 | 7.8 | 74.9 | 0.843 | 0 | 0 |
| `light` | 0.986 | 0.979 | 0.982 | 7.8 | 74.9 | 0.843 | 0 | 0 |
| `medium` | 0.986 | 0.979 | 0.982 | 7.8 | 74.9 | 0.843 | 0 | 0 |

### 1.3 合成组清理安全性逐用例检查

| 用例 | 模式 | 原始→清理后 | 过滤（真/额外） | 疑似保留 | Recall Δ | Precision Δ | F1 Δ | 声部 off→mode | 保留音符时间/音高/力度/声部完全一致 | 真音符被删明细 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `single_melody` | `light` | 12→12 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 1→1 | 是 | 无 |
| `single_melody` | `medium` | 12→12 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 1→1 | 是 | 无 |
| `block_chords` | `light` | 30→30 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 5→5 | 是 | 无 |
| `block_chords` | `medium` | 30→30 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 5→5 | 是 | 无 |
| `arpeggios` | `light` | 32→32 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 1→1 | 是 | 无 |
| `arpeggios` | `medium` | 32→32 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 1→1 | 是 | 无 |
| `dense_polyphony` | `light` | 57→57 | 0/0 | 2 | +0.0000 | +0.0000 | +0.0000 | 6→6 | 是 | 无 |
| `dense_polyphony` | `medium` | 57→57 | 0/0 | 2 | +0.0000 | +0.0000 | +0.0000 | 6→6 | 是 | 无 |
| `soft_notes` | `light` | 12→12 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 1→1 | 是 | 无 |
| `soft_notes` | `medium` | 12→12 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 1→1 | 是 | 无 |
| `fast_ornaments` | `light` | 22→22 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 1→1 | 是 | 无 |
| `fast_ornaments` | `medium` | 22→22 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 1→1 | 是 | 无 |
| `sustain_pedal` | `light` | 28→28 | 0/0 | 1 | +0.0000 | +0.0000 | +0.0000 | 6→6 | 是 | 无 |
| `sustain_pedal` | `medium` | 28→28 | 0/0 | 1 | +0.0000 | +0.0000 | +0.0000 | 6→6 | 是 | 无 |
| `long_overlap` | `light` | 15→15 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 5→5 | 是 | 无 |
| `long_overlap` | `medium` | 15→15 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 5→5 | 是 | 无 |
| `dynamics` | `light` | 14→14 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 1→1 | 是 | 无 |
| `dynamics` | `medium` | 14→14 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 1→1 | 是 | 无 |
| `irregular_rhythm` | `light` | 23→23 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 2→2 | 是 | 无 |
| `irregular_rhythm` | `medium` | 23→23 | 0/0 | 0 | +0.0000 | +0.0000 | +0.0000 | 2→2 | 是 | 无 |

说明：`过滤（真/额外）` 中“真”= 在 off 基线中与标注音高/起点（≤50 ms）匹配的检测音符被该模式删除；“额外”= 未匹配到标注的多余检测被删除。所有保留音符的 pitch/start/end/velocity/voice 与原始检测逐一相等，节拍网格与变体共用同一次识别结果，因此 Beat F1 与 onset/offset 对保留音符不变。

## 二、真实钢琴录音测试（MAESTRO v3.0.0 + ASAP 人工拍点）

- 夹具数：3；来源：MAESTRO v3.0.0 真实独奏钢琴录音；音符标注为 ASAP performance MIDI（note_on/note_off + CC64 延音踏板），拍点标注为 ASAP 人工 `performance_beats`。
- 许可与署名：CC BY-NC-SA 4.0 — Real piano audio and performance MIDI from MAESTRO v3.0.0 (Hawthorne et al., ICLR 2019), CC BY-NC-SA 4.0; beat annotations from ASAP (Foscarin et al., ISMIR 2020), CC BY-NC-SA 4.0.
- MAESTRO splits：train 1 段、validation 2 段；这些是随仓库提供的可复现回归夹具，**不是独立的 held-out test split**。
- 真实音频仅做单声道混合与 22050 Hz 重采样，不裁剪、不平移时间；原始 MAESTRO 成员与 SHA256 记录在 `benchmark_data/piano/real/manifest.json`。

- 实际配置：识别模式=高精度（Basic Pitch ONNX），音高阈值=0.5，最短音符=50 ms，量化=off，声部数=自动，清理默认=light，设备=auto。每个用例只识别一次；off/light/medium 由该次证据重新计算清理变体。

### 2.1 真实夹具描述（来自标注 MIDI / ASAP 拍点）

| 夹具 | 作曲家/曲目 | 标注音符 | 最大同时发声 | 力度范围 | 最短/中位/最长音 ms | 同时起音≥3 组 | 踏板事件 | 拍点数 | 拍间隔范围 s |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |
| `maestro_liszt_transcendental_etude_no1` | Liszt · Transcendental Etude No. 1 “Preludio” | 629 | 9 | 7–110 | 26.0 / 95.8 / 4831.2 | 51 | 517 | 92 | 0.253–1.714 |
| `maestro_chopin_etude_op10_no2` | Chopin · Etude Op. 10 No. 2 in A Minor | 1391 | 7 | 3–95 | 1.3 / 57.3 / 5951.8 | 173 | 650 | 193 | 0.303–0.957 |
| `maestro_schubert_moment_musical_no3` | Schubert · Moment musical No. 3 in F Minor | 1034 | 6 | 3–101 | 19.5 / 60.5 / 2871.1 | 158 | 1801 | 155 | 0.521–1.137 |

### 2.2 各真实夹具指标（按清理模式分表）

#### 原始 / off（未清理基线）

| 用例 | 标注音符 | 检出音符 | Precision | Recall | F1 | Onset 平均误差 ms | Offset 平均误差 ms | Beat F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Liszt · Transcendental Etude No. 1 “Preludio” (`maestro_liszt_transcendental_etude_no1`) | 629 | 199 | 0.894 | 0.283 | 0.430 | 9.4 | 173.2 | 0.477 |
| Chopin · Etude Op. 10 No. 2 in A Minor (`maestro_chopin_etude_op10_no2`) | 1391 | 515 | 0.967 | 0.358 | 0.523 | 6.3 | 54.1 | 0.888 |
| Schubert · Moment musical No. 3 in F Minor (`maestro_schubert_moment_musical_no3`) | 1034 | 656 | 0.909 | 0.576 | 0.705 | 7.5 | 166.4 | 0.492 |

#### 默认 light（轻度）

| 用例 | 标注音符 | 检出音符 | Precision | Recall | F1 | Onset 平均误差 ms | Offset 平均误差 ms | Beat F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Liszt · Transcendental Etude No. 1 “Preludio” (`maestro_liszt_transcendental_etude_no1`) | 629 | 198 | 0.899 | 0.283 | 0.430 | 9.4 | 173.2 | 0.477 |
| Chopin · Etude Op. 10 No. 2 in A Minor (`maestro_chopin_etude_op10_no2`) | 1391 | 514 | 0.969 | 0.358 | 0.523 | 6.3 | 54.1 | 0.888 |
| Schubert · Moment musical No. 3 in F Minor (`maestro_schubert_moment_musical_no3`) | 1034 | 654 | 0.910 | 0.575 | 0.705 | 7.5 | 166.2 | 0.492 |

#### medium（中度）

| 用例 | 标注音符 | 检出音符 | Precision | Recall | F1 | Onset 平均误差 ms | Offset 平均误差 ms | Beat F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Liszt · Transcendental Etude No. 1 “Preludio” (`maestro_liszt_transcendental_etude_no1`) | 629 | 194 | 0.912 | 0.281 | 0.430 | 9.2 | 172.6 | 0.477 |
| Chopin · Etude Op. 10 No. 2 in A Minor (`maestro_chopin_etude_op10_no2`) | 1391 | 514 | 0.969 | 0.358 | 0.523 | 6.3 | 54.1 | 0.888 |
| Schubert · Moment musical No. 3 in F Minor (`maestro_schubert_moment_musical_no3`) | 1034 | 646 | 0.919 | 0.574 | 0.707 | 7.5 | 166.1 | 0.492 |

### 2.3 真实组汇总（仅真实钢琴夹具内部平均）

| 清理模式 | Precision 均值 | Recall 均值 | F1 均值 | Onset MAE 均值 ms | Offset MAE 均值 ms | Beat F1 均值 | 过滤总数 | 过滤到已匹配真实音符 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `off` | 0.923 | 0.406 | 0.553 | 7.7 | 131.2 | 0.619 | 0 | 0 |
| `light` | 0.926 | 0.405 | 0.553 | 7.7 | 131.1 | 0.619 | 4 | 1 |
| `medium` | 0.934 | 0.405 | 0.553 | 7.7 | 130.9 | 0.619 | 16 | 3 |

### 2.4 真实组清理安全性逐夹具检查

| 用例 | 模式 | 原始→清理后 | 过滤（真/额外） | 疑似保留 | Recall Δ | Precision Δ | F1 Δ | 声部 off→mode | 保留音符时间/音高/力度/声部完全一致 | 真音符被删明细 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `maestro_liszt_transcendental_etude_no1` | `light` | 199→198 | 0/1 | 8 | +0.0000 | +0.0045 | +0.0005 | 4→4 | 是 | 无 |
| `maestro_liszt_transcendental_etude_no1` | `medium` | 199→194 | 1/4 | 4 | -0.0016 | +0.0179 | +0.0002 | 4→4 | 是 | E3@33.228s(suspect_short_no_onset) |
| `maestro_chopin_etude_op10_no2` | `light` | 515→514 | 0/1 | 2 | +0.0000 | +0.0019 | +0.0003 | 5→5 | 是 | 无 |
| `maestro_chopin_etude_op10_no2` | `medium` | 515→514 | 0/1 | 2 | +0.0000 | +0.0019 | +0.0003 | 5→5 | 是 | 无 |
| `maestro_schubert_moment_musical_no3` | `light` | 656→654 | 1/1 | 25 | -0.0010 | +0.0013 | -0.0003 | 5→5 | 是 | G#4@23.638s(suspect_low_confidence_isolated,suspect_short_no_onset) |
| `maestro_schubert_moment_musical_no3` | `medium` | 656→646 | 2/8 | 17 | -0.0019 | +0.0110 | +0.0018 | 5→5 | 是 | G#4@23.638s(suspect_short_no_onset); G#4@33.981s(suspect_overtone_weak_fundamental) |

Real acoustic piano recordings from MAESTRO v3.0.0 with ASAP performance MIDI and human beat annotations. Not synthetic, not mixed with synthetic averages, and not a commercial multi-instrument mix. MIDI note_off is key release; sustain-pedal ringing extends acoustic offsets and is reported as offset error. Selected MAESTRO splits: train=1, validation=2. These bundled fixtures are regression fixtures, not an independent held-out test split.

## 三、清理安全性结论与已知局限

- 合成组实测 `light`：过滤 0 个检测音符，其中已匹配真实标注 0 个、未匹配额外音符 0 个；弱音被删 0 个、装饰音被删 0 个、和弦内真实音被删 0 个；疑似保留 3 个。
- 合成组实测 `medium`：过滤 0 个检测音符，其中已匹配真实标注 0 个、未匹配额外音符 0 个；弱音被删 0 个、装饰音被删 0 个、和弦内真实音被删 0 个；疑似保留 3 个。
- 真实组实测 `light`：过滤 4 个检测音符，其中已匹配真实标注 1 个、未匹配额外音符 3 个；弱音被删 0 个、和弦内真实音被删 0 个；Recall 相对 off 最小变化 -0.00096；出现真实匹配音符被删的夹具：`maestro_schubert_moment_musical_no3`。
- 真实组实测 `medium`：过滤 16 个检测音符，其中已匹配真实标注 3 个、未匹配额外音符 13 个；弱音被删 0 个、和弦内真实音被删 2 个；Recall 相对 off 最小变化 -0.00193；出现真实匹配音符被删的夹具：`maestro_liszt_transcendental_etude_no1`、`maestro_schubert_moment_musical_no3`。
- **已发现的基线局限（本阶段未改清理规则）**：真实组中默认 `light` 删除了 1 个已匹配音符（maestro_schubert_moment_musical_no3）；`medium` 删除了 3 个已匹配音符（maestro_liszt_transcendental_etude_no1、maestro_schubert_moment_musical_no3）；逐音时间/音高/原因见上表。合成钢琴用例的弱音、装饰音、和弦在 `light`/`medium` 下均未被误删；真实组召回损失很小但并非为零，自动清理结果仍需人工听辨复核。
- 清理模块不修改任何音符：所有保留音符的起止时间、音高、力度、声部与原始结果完全一致；`raw.mid`、`notes_raw.json`、节拍网格不随清理模式改变，`cleaned.mid` 为独立副本。
- 弱音、装饰音、和弦、密集复调、长音重叠等专项用例的逐音删除明细见上表；任何被删的真实匹配音符都会在该表逐一列出，而不只给平均值。
- 当清理调用缺少足够音频证据（CQT 基频能量网格或音高专属 onset 激活网格缺失/为空/形状错误/含非有限值）时，清理只保留并标记 `suspect_*`，不执行删除；正常流水线始终提供两套网格，因此既有 off/light/medium 阈值与判定公式保持不变。
- 真实录音的 Offset Error 按标准 MIDI 的键释放（note_off）计；真实钢琴延音踏板会让声音持续到抬踏板，因此有踏板的真实片段 Offset Error 天然偏大，这是标注语义与声学尾音的差异，不是清理改变了音符时间。
- 合成钢琴是固定加法谐波模型（有限泛音、固定衰减、无击弦噪声/击弦共鸣），十类合成成绩不能证明真实录音准确率；真实夹具只有 3 段独奏古典钢琴，也不等于流行钢琴混音、多乐器混音或所有演奏风格。
- 真实音符的力度/延音时间来自 Disklavier/ASAP 标注，踏板下的实际发声衰减、记谱时值与音频起音存在标注误差；Beat F1 仅表示与 ASAP 人工拍点的一致性。

## 四、复现命令

```powershell
.\.venv\Scripts\python.exe -m transcription_engine piano-benchmark --suite all --output-dir outputs\piano_regression
.\.venv\Scripts\python.exe -m transcription_engine piano-benchmark --suite synthetic --output-dir outputs\piano_synthetic
.\.venv\Scripts\python.exe -m transcription_engine piano-benchmark --suite real --output-dir outputs\piano_real
```
