# 第四阶段第一项：真实钢琴漏音诊断报告

- 报告类型：`piano_recall_diagnostics`
- 生成时间：`2026-12-22T02:00:11+08:00`
- 引擎版本：`2.0.0-alpha.1`
- 诊断版本：`2`
- 数据：real_piano_recordings（真实钢琴数据，未与合成测试混算）
- 许可/署名：CC BY-NC-SA 4.0 — Real piano audio and performance MIDI from MAESTRO v3.0.0 (Hawthorne et al., ICLR 2019), CC BY-NC-SA 4.0; beat annotations from ASAP (Foscarin et al., ISMIR 2020), CC BY-NC-SA 4.0.

> Real MAESTRO v3.0.0 audio with ASAP performance MIDI. The three bundled fixtures are regression fixtures, not an independent held-out split. Synthetic piano cases are not included or pooled.

## 1. 结论摘要

- 三段真实钢琴夹具共有 **3054** 个标注音符，原始（off）检出 **1370** 个；一对一无误匹配 **1272** 个、漏检 **1782** 个、多余检出 **98** 个。
- 官方指标（off 宏平均）：Precision **0.92333**、Recall **0.40580**、F1 **0.55261**。
- 与提交基线 `docs/benchmarks/piano_real_results.json` 的 real 组宏平均**一致**（最大绝对差 0.00000000）。

### 夹具概览

| 夹具 | MAESTRO split | 参考音符 | 原始检出 | 正确 | 漏检 | 多余 | off Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| maestro_liszt_transcendental_etude_no1 | validation | 629 | 199 | 178 | 451 | 21 | 0.283 |
| maestro_chopin_etude_op10_no2 | train | 1391 | 515 | 498 | 893 | 17 | 0.358 |
| maestro_schubert_moment_musical_no3 | validation | 1034 | 656 | 596 | 438 | 60 | 0.576 |

### 官方指标（三段真实钢琴宏平均，非微平均）

| 模式 | Note Precision | Note Recall | Note F1 | onset 平均绝对误差 ms | offset 平均绝对误差 ms | Beat F1 |
| --- | --- | --- | --- | --- | --- | --- |
| off | 0.92333 | 0.40580 | 0.55261 | 7.717 | 131.204 | 0.61911 |
| light | 0.92588 | 0.40548 | 0.55276 | 7.715 | 131.148 | 0.61911 |
| medium | 0.93358 | 0.40463 | 0.55337 | 7.666 | 130.928 | 0.61911 |

说明：官方 Note 匹配规则保持不变（同 MIDI 音高、起音绝对误差 ≤50 ms，最大基数一对一指派）。诊断假设、分类和证据不参与上面任何指标的分子或分母。

- 时值分层中召回最低的档位是 **<=40 ms**（127/570，22.3%）。
- 多标签中 **短音/快速装饰音** 命中 1217/1782（68.3%）的漏检，是覆盖面最大的标签。
- 力度分层中召回最低的档位是 **<=40**（70/299，23.4%）；低力度很重要，但低力度标签只占漏检的一部分，不能单独解释全部漏检。
- 音区分层中召回最低的是 **bass**（32.0%）。
- 起音簇中的位置分层召回最低的是 **inner**（26.2%）。
- 和弦内声部召回 26.2%，低于最高声部的 51.9%。
- 同时起音簇 ≥6 音时召回降至 16.0%（单音层 44.9%）。
- 局部音频能量最低的召回档是 **<= -10 dB**（20.6%，68 个参考）；但高能量档 **> 6 dB** 的召回也只有 46.4%，因此音频能量不是唯一解释维度。
- Basic Pitch 音符激活峰值中位数：漏检 **0.3332**，正确识别 **0.6796**；无解码候选且有效音符窗口内无任何帧达到 frame 阈值的漏检有 **1460** 条，解码重放中存在候选但最终未匹配 raw 输出的有 **35** 条。
- 对全部 **1451** 个解码候选按候选索引做一对一阶段追踪：**1370** 个到达 `result.notes`，**81** 个在到达前消失（其中 cleanup 合并 79、泛音过滤 2）；无候选丢在声部未分配阶段，未知归因 **0** 条。
- 上述 35 条“有解码候选但漏检”并非全部解码后丢失：**24** 条确实在 `result.notes` 前消失（同音高清理合并 23、泛音过滤 1），另有 **11** 条仍在 `result.notes` 中，只是最终起音偏差超出官方 50 ms 容差；这些不能记为融合/声部丢失。

## 2. 匹配与误差拆分

总计：参考 3054，检出 1370，正确 1272，漏检 1782，多余 98。

计数恒等式（每个夹具与总计都成立，并由测试锁定）：

- `正确 + 漏检 = 参考音符数`
- `正确 + 多余 = 检出音符数`
- `多余检出声部（误检）` 只统计官方未匹配的估计音符；诊断假设不会把它们变成匹配。

| 夹具 | 音高错配候选 | 起音偏差候选 | 无候选 | 漏检合计 |
| --- | --- | --- | --- | --- |
| maestro_liszt_transcendental_etude_no1 | 7 | 5 | 439 | 451 |
| maestro_chopin_etude_op10_no2 | 2 | 11 | 880 | 893 |
| maestro_schubert_moment_musical_no3 | 6 | 27 | 405 | 438 |

诊断假设的定义：

- **音高错配候选**：一条尚未被官方匹配使用的估计音符，与漏检参考音符的起音差 ≤50 ms、音高不同且不超过 12 个半音；按起音差（再按音高差小者优先）一对一指派。
- **起音偏差候选**：一条尚未使用的同音高估计音符，起音差 >50 ms 且 ≤250 ms；按起音差一对一指派。
- 两类候选互斥、各自一对一；它们只是待核验假设，绝不能解释为 Recall 已提高。

### 起音、时值和释放偏差（仅统计官方正确匹配）

| 误差项 | 值 |
| --- | --- |
| 起音绝对误差（均值 / 中位数 ms） | 7.285 / 5.090 |
| 起音有符号偏差（均值 / 中位数 ms；正=偏晚） | 3.196 / 2.335 |
| 时值绝对误差（均值 / 中位数 ms） | 122.219 / 50.783 |
| 释放时间绝对误差（均值 / 中位数 ms） | 123.357 / 51.268 |
| 时值误差 >50 / >100 ms 的匹配数 | 640 / 448 |
| 释放偏差 >50 / >100 ms 的匹配数 | 651 / 448 |
| 起音误差分布 0–10 / 10–25 / 25–50 ms | 998 / 225 / 49 |

说明：官方匹配不要求时值一致，因此时值/释放偏差统计的是已正确匹配的音符，并不改变 Note Recall。释放误差会受延音踏板、MIDI note_off 语义和检测尾音影响，不能单独解释为节奏问题。

## 3. 漏检分类统计

分类是多标签的（一条漏检可属于多个类型）；下表先给出多标签计数，再给出互斥主分类计数。主分类按固定优先级取第一个命中的标签，因此主分类合计严格等于漏检总数。

### 多标签分类（可重叠，占漏检比例）

| 类别 | 漏检数 | 占漏检比例 |
| --- | --- | --- |
| 弱音/低力度 (`weak_or_low_velocity`) | 229 | 12.9% |
| 快速装饰音/短音符 (`fast_ornament_or_short`) | 1217 | 68.3% |
| 和弦内声部 (`chord_inner_voice`) | 555 | 31.1% |
| 同时起音密集复调 (`simultaneous_dense_polyphony`) | 701 | 39.3% |
| 长音/重叠音 (`long_or_overlapping`) | 776 | 43.5% |

### 互斥主分类（按优先级，合计=漏检总数）

| 主分类 | 漏检数 | 占漏检比例 |
| --- | --- | --- |
| 弱音/低力度 (`weak_or_low_velocity`) | 229 | 12.9% |
| 快速装饰音/短音符 (`fast_ornament_or_short`) | 1047 | 58.8% |
| 和弦内声部 (`chord_inner_voice`) | 130 | 7.3% |
| 同时起音密集复调 (`simultaneous_dense_polyphony`) | 92 | 5.2% |
| 长音/重叠音 (`long_or_overlapping`) | 202 | 11.3% |
| 其他无法归类 (`other_unclassified`) | 82 | 4.6% |

### 分夹具主分类

| 夹具 | 弱音/低力度 | 装饰音/短音 | 和弦内声部 | 密集复调 | 长音/重叠 | 其他 |
| --- | --- | --- | --- | --- | --- | --- |
| maestro_liszt_transcendental_etude_no1 | 11 | 155 | 81 | 41 | 120 | 43 |
| maestro_chopin_etude_op10_no2 | 82 | 666 | 30 | 46 | 41 | 28 |
| maestro_schubert_moment_musical_no3 | 136 | 226 | 19 | 5 | 41 | 11 |

阈值/口径：

- 弱音：参考 MIDI velocity ≤ 40。
- 快速装饰音/短音：标注时值 ≤ 0.08 s 或 flag 含 `ornament`。
- 和弦内声部：同时起音簇（锚点 35 ms 内，≥3 个音符）中音高严格位于最低—最高之间。
- 同时起音密集复调：同一同时起音簇 ≥ 4 个参考音符。
- 长音/重叠音：时值 ≥ 0.5 s，或与另一参考音符重叠 ≥ 0.05 s。
- 音区：低音区 ≤ B2（MIDI 47）、中音区 C3–B4（MIDI 48–71）、高音区 ≥ C5（MIDI 72）；音区是独立维度，不参与上述主分类优先级。
- 上述阈值是描述性诊断口径，不是优化后阈值；未修改任何识别/清理阈值。

### 分层召回（汇总三段真实钢琴；召回 = 正确 / 参考）

**音区**

| 分层 | 参考 | 正确 | 漏检 | 召回率 |
| --- | --- | --- | --- | --- |
| 低音区 (bass) | 303 | 97 | 206 | 32.0% |
| 中音区 (mid) | 1485 | 586 | 899 | 39.5% |
| 高音区 (treble) | 1266 | 589 | 677 | 46.5% |

**力度（MIDI velocity）**

| 分层 | 参考 | 正确 | 漏检 | 召回率 |
| --- | --- | --- | --- | --- |
| <=40 | 299 | 70 | 229 | 23.4% |
| 41-60 | 926 | 256 | 670 | 27.6% |
| 61-80 | 1385 | 764 | 621 | 55.2% |
| 81-100 | 406 | 170 | 236 | 41.9% |
| 101-127 | 38 | 12 | 26 | 31.6% |

**标注时值**

| 分层 | 参考 | 正确 | 漏检 | 召回率 |
| --- | --- | --- | --- | --- |
| <=40 ms | 570 | 127 | 443 | 22.3% |
| 40-60 ms | 820 | 308 | 512 | 37.6% |
| 60-80 ms | 528 | 266 | 262 | 50.4% |
| 80-120 ms | 599 | 278 | 321 | 46.4% |
| 120-250 ms | 252 | 144 | 108 | 57.1% |
| 250-500 ms | 211 | 114 | 97 | 54.0% |
| >500 ms | 74 | 35 | 39 | 47.3% |

**同时起音簇中的位置（声部代理，不是人工真值声部）**

| 分层 | 参考 | 正确 | 漏检 | 召回率 |
| --- | --- | --- | --- | --- |
| solo | 1006 | 452 | 554 | 44.9% |
| lowest | 648 | 287 | 361 | 44.3% |
| inner | 752 | 197 | 555 | 26.2% |
| highest | 648 | 336 | 312 | 51.9% |
| unison | 0 | 0 | 0 | — |

**同时起音簇大小**

| 分层 | 参考 | 正确 | 漏检 | 召回率 |
| --- | --- | --- | --- | --- |
| 1 | 1006 | 452 | 554 | 44.9% |
| 2 | 532 | 287 | 245 | 53.9% |
| 3 | 537 | 255 | 282 | 47.5% |
| 4-5 | 697 | 233 | 464 | 33.4% |
| 6+ | 282 | 45 | 237 | 16.0% |

**起音时已发声音符数（重叠代理）**

| 分层 | 参考 | 正确 | 漏检 | 召回率 |
| --- | --- | --- | --- | --- |
| 0 | 869 | 502 | 367 | 57.8% |
| 1 | 769 | 363 | 406 | 47.2% |
| 2 | 665 | 221 | 444 | 33.2% |
| 3+ | 751 | 186 | 565 | 24.8% |

**与其他参考音符最大重叠时长**

| 分层 | 参考 | 正确 | 漏检 | 召回率 |
| --- | --- | --- | --- | --- |
| <20 ms | 533 | 317 | 216 | 59.5% |
| 20-50 ms | 1173 | 388 | 785 | 33.1% |
| 50-100 ms | 835 | 306 | 529 | 36.6% |
| 100-250 ms | 260 | 131 | 129 | 50.4% |
| >=250 ms | 253 | 130 | 123 | 51.4% |

## 4. 音频局部能量、CQT 基频与 Basic Pitch 激活证据

以下证据针对被漏检的参考音符测量，并给出正确识别音符的同口径对照；每个漏检音符的逐项数值在 JSON 的 `reference_notes[].evidence` 中。

- **局部音频能量**：预处理后的 22050 Hz 单声道波形，从参考音符起音到 `min(标注结束, 起音+0.15 s)` 的 RMS 与峰值；相对 dB 为相对整曲 RMS。
- **CQT 基频**：已有的 `compute_cqt_pitch_energy` 基频能量网格，取该参考 MIDI 音高在音符窗口内的峰值/均值（原模型/后处理未改）。
- **Basic Pitch 激活**：该参考音高的 `note_activations` 在音符窗口内（起音到 min(标注结束, 起音+0.15 s)）的峰值/均值/达到阈值帧数；`onset_activations` 在参考起音 ±0.05 s 的峰值。只有窗口内真实采样帧参与这些统计和阈值判断。
- **Fallback 与 unavailable**：窗口内无采样帧时，保留最近帧的数值到 `*_window_fallback` 供人工查看，但不计入窗口峰值/均值、阈值帧数、分层或激活判断；该模态窗口标记为 `fallback_outside_window`，阈值状态标记为 `unavailable`。连时间轴采样帧也不存在时记为 `unavailable_no_pitch_frames`。
- **解码重放证据**：用同一份内存激活与同一配置重跑 `decode_note_events`，其候选数必须与流水线 `pitch.decoded_notes` 一致；重放结果仅用于定位阶段。

### 正确识别 vs 漏检：证据分布（中位数 / 均值）

| 证据 | 正确识别（中位数 / 均值） | 漏检（中位数 / 均值） |
| --- | --- | --- |
| 局部 RMS (dBFS) | -21.889 / -21.997 | -20.514 / -20.912 |
| 局部 RMS 相对整曲 (dB) | -0.343 / -0.252 | 0.220 / -0.171 |
| CQT 基频峰值 | 1.32383 / 1.49144 | 0.69129 / 0.88916 |
| CQT 基频均值 | 1.02332 / 1.17442 | 0.51425 / 0.69922 |
| Basic Pitch 音符激活峰值 | 0.6796 / 0.6835 | 0.3332 / 0.3393 |
| Basic Pitch 音符激活均值 | 0.6303 / 0.6345 | 0.3019 / 0.3106 |
| Basic Pitch onset 激活峰值 | 0.8718 / 0.8556 | 0.6519 / 0.6199 |
| 音符窗口内 ≥frame 阈值帧数 | 6.00 / 6.66 | 0.00 / 0.68 |

### 窗口有效性（分别统计有效窗口、fallback 窗口与不可用窗口）

下表为漏检音符；有效窗口才进入上述分布、阈值判断和分层。fallback 数值仅保留在逐音符 JSON 供人工诊断。

| 模态 | 漏检参考 | 有效窗口 | fallback 窗口 | 不可用窗口 |
| --- | --- | --- | --- | --- |
| Basic Pitch 音符激活窗口 | 1782 | 1775 | 7 | 0 |
| Basic Pitch onset 激活窗口 | 1782 | 1782 | 0 | 0 |
| CQT 基频窗口 | 1782 | 1775 | 7 | 0 |

### 激活阈值观察

- frame 阈值：0.500；onset 阈值：0.500。
- 漏检中，音符窗口内没有任何达到 frame 阈值的帧：**1463** 条；峰值达到 frame 阈值：**312** 条。
- 漏检中，onset 激活峰值低于 onset 阈值：**416** 条。
- 因没有有效窗口帧而标记为阈值 `unavailable` 的漏检：frame **7** 条、onset **0** 条；其中音符窗口 fallback 被排除出阈值判断的分别为 **7** / **0** 条。这些不计入“有激活”或“无激活”，只记为不可用。

### 证据分层召回

**局部音频能量（相对整曲 dB）**

| 分层 | 参考 | 正确 | 漏检 | 召回率 |
| --- | --- | --- | --- | --- |
| <= -10 dB | 68 | 14 | 54 | 20.6% |
| -10 to -6 dB | 241 | 102 | 139 | 42.3% |
| -6 to -3 dB | 477 | 224 | 253 | 47.0% |
| -3 to 0 dB | 758 | 341 | 417 | 45.0% |
| 0 to 3 dB | 734 | 299 | 435 | 40.7% |
| 3 to 6 dB | 569 | 196 | 373 | 34.4% |
| > 6 dB | 207 | 96 | 111 | 46.4% |

**Basic Pitch 音符激活峰值**

| 分层 | 参考 | 正确 | 漏检 | 召回率 |
| --- | --- | --- | --- | --- |
| <0.10 | 13 | 0 | 13 | 0.0% |
| 0.10-0.30 | 777 | 0 | 777 | 0.0% |
| 0.30-0.50 | 676 | 3 | 673 | 0.4% |
| 0.50-0.70 | 1034 | 731 | 303 | 70.7% |
| >=0.70 | 547 | 538 | 9 | 98.4% |

**Basic Pitch onset 激活峰值**

| 分层 | 参考 | 正确 | 漏检 | 召回率 |
| --- | --- | --- | --- | --- |
| <0.10 | 0 | 0 | 0 | — |
| 0.10-0.30 | 135 | 0 | 135 | 0.0% |
| 0.30-0.50 | 282 | 1 | 281 | 0.4% |
| 0.50-0.70 | 695 | 58 | 637 | 8.3% |
| >=0.70 | 1942 | 1213 | 729 | 62.5% |

**CQT 基频峰值**

| 分层 | 参考 | 正确 | 漏检 | 召回率 |
| --- | --- | --- | --- | --- |
| <0.10 | 42 | 0 | 42 | 0.0% |
| 0.10-0.30 | 307 | 35 | 272 | 11.4% |
| 0.30-0.60 | 619 | 169 | 450 | 27.3% |
| 0.60-1.00 | 669 | 244 | 425 | 36.5% |
| 1.00-2.00 | 948 | 510 | 438 | 53.8% |
| >=2.00 | 462 | 314 | 148 | 68.0% |

### 证据组 × 互斥主分类（条数）

证据组按“是否有解码候选但最终未匹配 → 有效窗口是否达到 frame 阈值”归类；注意有解码候选但未匹配不等于候选已经丢失，精确阶段见下节追踪；各行总数合计为漏检总数。

| 证据组 | 合计 | 弱音/低力度 | 短音/装饰音 | 内声部 | 密集复调 | 长音/重叠 | 其他 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 有解码候选但未匹配 raw 输出 | 35 | 2 | 21 | 2 | 4 | 6 | 0 |
| 无候选且阈值窗口不可用 | 7 | 6 | 1 | 0 | 0 | 0 | 0 |
| 无候选且无 ≥阈值帧 | 1460 | 187 | 882 | 98 | 74 | 161 | 58 |
| 无候选但有 ≥阈值帧 | 280 | 34 | 143 | 30 | 14 | 35 | 24 |

### 解码候选阶段追踪（终点：`result.notes`）

仅对新解码候选、事件融合和声部分配做只读快照，并以解码候选索引逐一映射到最终 `result.notes`；不改变音符输出，也不改变任何阈值。终点就是官方评估使用的 raw/off 音符，cleanup 副本、量化和 MIDI 导出发生在其后，均不算作这些漏检候选的损失阶段。

| 阶段 | 输入候选 | 输出候选 | 本阶段终止候选 |
| --- | --- | --- | --- |
| `decoded_candidates` | — | 1451 | 0 |
| `validated` | 1451 | 1451 | 0 |
| `onset_snapped` | 1451 | 1451 | 0 |
| `very_short_filtered` | 1451 | 1451 | 0 |
| `same_pitch_cleanup_1` | 1451 | 1401 | 50 |
| `overtone_filtered` | 1401 | 1399 | 2 |
| `same_pitch_cleanup_2` | 1399 | 1370 | 29 |
| `monophonic_restricted` | 1370 | 1370 | 0 |
| `fusion_output` | 1370 | 1370 | 0 |
| `voice_assignment_output` | 1370 | 1370 | 0 |

- **全部解码候选**：1451 个中，**1370** 个到达 `result.notes`，**81** 个在到达前消失。消失阶段：同音高清理合并/去重 79（第一次 50、第二次 29）、泛音过滤 2；声部未分配 0。仍未确定的候选数为 **0**。
- **35 条有解码候选但漏检的核对**：这些 `decoded_candidate_outcome` 只表示 raw 输出没有官方匹配，35 条中有 **24** 条确实在到达 `result.notes` 前消失：同音高清理合并 23（第一次 14、第二次 9）、泛音过滤 1；全部是 `merged_same_pitch_continuation` 或 `filtered_overtone`，没有声部未分配，也**没有 `unknown`**。
- **仍在 raw 输出但未匹配**：另有 **11** 条在 `result.notes` 中仍能找到对应的一对一候选，不是解码后丢失；其最终起音绝对偏差为 **54.369–79.369 ms**（中位数 59.816 ms），其中 11 条超出 50 ms 官方匹配容差。它们应归因于最终 raw 输出的起音偏差，而不是融合删除了候选；是否由起音对齐造成仍需单独核验。

## 5. 证据支持与待调查

这里把“有直接测量证据支持的定位”与“只能待调查”分开；即使有证据，也不等于经试听确认的因果结论。

### 有直接测量证据支持的定位

- **解码候选阶段追踪**：35 条有解码候选但漏检的参考音符中，**24** 条确实在 `result.notes` 前消失（同音高清理合并 23、泛音过滤 1）；其余 **11** 条仍在 `result.notes` 中，只是最终起音偏差超出 50 ms 官方匹配容差，并不是候选被融合或声部阶段删除。全量 1451 个解码候选中有 81 个在到达 `result.notes` 前消失，声部未分配 0，仍标为 `unknown` 的候选 **0** 条。追踪以 `result.notes` 为终点，不把其后的 cleanup 副本或 MIDI 导出列为损失阶段。
- **模型/解码输入未达到阈值**：1460 条漏检既无解码候选，其参考音高在**有效音符窗口**内也没有任何帧达到 frame 阈值；另有 416 条漏检的 onset 激活峰值低于 onset 阈值。这些是模型激活层面的直接测量事实。
- **窗口证据不可用**：7 条漏检没有有效音符窗口帧，阈值状态明确为 `unavailable`，不能判为有激活或无激活；其中 7 条保留了最近帧 fallback 数值，但已从阈值与分布中排除。这些 fallback 只供人工诊断，不进入激活结论。
- **无解码候选但激活已达到 frame 阈值**：280 条。这说明不能简单归因为“整段激活都低于阈值”；可能还与 onset 峰值、最短时长、同音高去重或候选覆盖有关，列为待调查。
- **音高错配候选**：15 条漏检有同起音窗口、不同音高的未使用检出作一对一候选；**起音偏差候选**：43 条漏检有同音高、起音在 50–250 ms 外的未使用检出。两项都是待核验的假设，不改变官方匹配。
- 上述 `note_activation_peak`、`onset_activation_peak`、`cqt_fundamental_*` 与局部 RMS 都是有效窗口内测得的数值（fallback 单列且不参与阈值）；它们描述关联，不单独证明原因。

### 只能归为待调查

- **无任何诊断候选**：1724 条漏检（没有同起音的音高错配候选，也没有 250 ms 内同音高的起音偏差候选）。这些只能结合逐音符激活/音频证据继续人工试听和调查，不能从本报表直接归因。
- **主分类为其他无法归类**：82 条漏检没有命中弱音、短音、内声部、密集同时起音或长音/重叠标签；这并不表示它们“不弱、不短”，只是未落入当前描述性阈值。
- 音频能量较低、短时值、内声部等分类是相关分层；不能把“处于该类别”直接写成已确认的漏检原因。
- 真实参考 MIDI 所有音符都在 channel 0，**没有独立的人工声部真值**；`chord_position` 只是同时起音簇中位置的高/中/低代理。

## 6. 漏检明细与复现

完整逐音符明细在机器可读 JSON 中：`reference_notes` 包含每个参考音符（`status` 为 `matched` 或 `missed`）。每个 `missed` 条目包含`start_s`、`end_s`、`duration_ms`、`pitch`、`pitch_name`、`velocity`、`pitch_region`、`miss_categories`、`miss_primary_category`、`detection_hypothesis`、`basic_pitch_decoded_candidate`、`decoded_candidate_outcome` 信息，以及 `evidence` 子对象中的局部 RMS、CQT 基频、Basic Pitch 音符/onset 激活值。`estimated_notes` 包含每个检出音符（`status` 为 `matched` 或 `extra`）及配对的参考索引。
证据的窗口有效性和 fallback 数值在 `evidence` 的 `*_window_status`、`*_threshold_status`、`*_window_frames`、`*_window_fallback` 字段中；`decoded_candidate_trace` 给出该漏检对应解码候选的阶段/处置，完整逐候选一对一追踪位于 `recall_diagnostics.decoded_candidate_trace`。

复现命令（在仓库根目录）：

```powershell
.\.venv\Scripts\python.exe -m transcription_engine piano-recall-diagnostics `
  --output-dir outputs\piano_recall_diagnostics
.\.venv\Scripts\python.exe -m transcription_engine piano-benchmark --suite real `
  --output-dir outputs\piano_recall_regression
.\.venv\Scripts\python.exe -m pytest -q
```

本报告与已提交的 JSON 是同一诊断模块生成的两个视图；JSON 位于 `docs/benchmarks/piano_recall_diagnostics.json`。

## 7. 局限

- Reference MIDI has a single channel (voice 0) for every note; it has no independent ground-truth voice labels. chord_position is a positional proxy inside simultaneous onset clusters.
- Category thresholds are explicit descriptive cut-offs, not causal claims or optimized settings.
- MIDI velocity is annotation velocity, not measured audio loudness; local RMS/activation/CQT are observational evidence and do not prove causality.
- MIDI note_off is key release; sustain-pedal ringing and duration differences are not separated by this diagnostic.
- Pitch-mismatch and onset-deviation links are candidate hypotheses between unused notes; they are not verified by listening and never change official matches.
- Nearest-frame fallback values are outside the requested evidence window and are retained only for manual diagnosis; they are not valid window-frame measurements and never determine activation-threshold state.
- Candidate-stage tracking is a read-only replay snapshot of fusion/voice assignment and ends at result.notes. It identifies the stage recorded by this implementation, not a causal judgment about why a rule fired; unresolved branches remain unknown.
- A candidate that reaches result.notes but is not officially matched reflects final onset/output matching (for example onset error above 50 ms), not deletion in fusion or voice assignment; the stage trace does not by itself prove what moved the onset.
- The three MAESTRO fixtures include train (1) and validation (2): they are regression fixtures, not an independent held-out test set.
- No per-note listening audit or manual score inspection was performed in this stage.
