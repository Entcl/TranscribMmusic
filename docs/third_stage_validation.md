# 第三阶段验证报告

- 验证日期：2026-12-21
- 基线：`main` @ `c0382fc`（第三阶段清理 A/B 与钢琴专项回归实现）
- 功能分支：`feature/third-stage-validation`
- 原则：只修复验证/安全性问题；不重写识别架构，不替换 Basic Pitch ONNX，
  不修改 `off/light/medium` 清理规则、默认配置、阈值、节拍或量化基线。

## 1. 验证范围

本轮对第三阶段的 A/B 对比、独立 MIDI 导出、同音色试听渲染、被过滤音符局部
音频切片、UI/CLI 入口、钢琴合成/真实回归和已提交的基准证据做了独立核查。
发现的问题均先写成可复现的回归测试或负例测试，再修复到通过。

## 2. 发现并修复的问题

| 问题 | 修复 | 回归覆盖 |
| --- | --- | --- |
| `generate_cleanup_ab(overwrite=False)` 仍会无条件替换已存在的 `ab_report.json` | 写入前检查全部计划产物（MIDI、渲染 WAV、clips、报告）；默认无覆盖时任何旧产物都会先触发 `FileExistsError` | `test_generate_cleanup_ab_refuses_report_only_overwrite` |
| 目标位置若是指向 `raw.mid` 的硬链接，`overwrite=True` 的字节复制会改写原 MIDI | `raw_off.mid` 改为临时文件 + `os.replace`；同时在写入前用路径解析与 `os.path.samefile` 拒绝原文件及其硬链接 | `test_write_variant_midis_refuses_a_hard_link_to_the_original` |
| `raw_equals_off` 与 `safety` 字段是硬编码 `True`，并没有验证 | 根据原始音符、三种模式音符的多重集合和共享 `beat_grid` 实际计算；核心字段不一致时 `generate_cleanup_ab` 直接失败 | `test_build_comparison_safety_flags_are_measured_and_gate_generation` |
| A/B 变体 MIDI 写出后没有回读校验（原读取测试只覆盖部分字段） | `write_variant_midis` 对 off/light/medium 三个文件调用 `validate_midi`，失败抛 `MidiValidationError` | `test_cleanup_ab_variants_render_clips_and_never_touch_original_files` |
| `midi_io` 只记录 CC64 踏板事件，试听渲染不延长被踏板保持的音符 | 新增按通道生效的 `apply_sustain_pedal`，渲染读取实际导出的 MIDI 时应用踏板区间；新增 `sustained_note_count` 输出字段 | `test_apply_sustain_pedal_is_channel_aware_and_stops_at_pedal_up`、`test_render_midi_to_wav_holds_notes_until_cc64_pedal_up` |
| MIDI type 2 是独立时间线集合，旧代码却把多条轨道合并到一条时间线 | 明确拒绝 type 2 并给出原因；类型 0/1 保持原有行为 | `test_read_midi_rejects_type_2_timeline_merging` |
| CLI 的 `ab` 复用同一输出目录时无提示覆盖旧结果 | `run_cleanup_ab` 默认拒绝非空 `base/` 或 `ab/`；CLI 新增显式 `--overwrite`，未确认前不会改写旧结果 | `test_cli_ab_writes_three_variants_and_rendered_auditions_without_touching_raw` |
| UI 的“下载全部结果 ZIP”在 A/B 面板生成前就已创建，且之后不会重建，因此永远缺少 `ab/` | 改为 A/B 面板运行后重建 ZIP，自动加入 `score/ab/` 下 MIDI、渲染 WAV、clips 和报告 | `test_new_engine_streamlit_tab_runs_and_shows_outputs` |
| 源音频缺失时先生成 MIDI/WAV 再在局部切片阶段失败，默认 `overwrite=False` 重试被残留文件挡住 | 写任何 A/B 产物前先解码校验局部切片源；缺失输入不会留下半成品 | `test_generate_cleanup_ab_validates_clip_source_before_writing` |
| 真实钢琴夹具从 manifest 抄写哈希但不校验实际文件；缺失文件仍会被列为可用 | 校验音频/MIDI 的实际 SHA256 与字节数（不一致即失败），`available_real_piano_fixtures` 只返回实际存在文件的夹具 | `test_real_piano_fixture_content_hash_is_verified` |
| 钢琴 Markdown 固定声称“高精度/CPU/默认阈值 0.50/10 类”，非默认配置或子集运行会被误报 | 从实际 `config`、`case_count` 和夹具 splits 生成报告；空合成选择给出明确错误 | `test_piano_markdown_reports_actual_config_instead_of_hardcoded_defaults`、`test_piano_synthetic_empty_selection_raises_clear_error` |
| `fast_onset_interval_count_le_80ms` 把同时和弦的 0 间隔算作快速起音；同时起音按 35 ms 桶统计与和弦聚类口径不一致 | 只统计去重后的相邻起音；同时起音组复用统一和弦聚类；已重跑并更新合成/真实钢琴证据 | `test_piano_synthetic_suite_covers_all_required_categories` 及重生成的基准 JSON |
| 钢琴回归的原始文件不变/off 等价等“不变量”有常量直接写死 | 记录 A/B 前后的原始 MIDI SHA256 并实际比较；`raw_equals_off`、共享 beat grid、保留音符子集均由运行结果计算 | `test_piano_synthetic_regression_gate_and_cleanup_safety`、`test_real_piano_regression_gate_and_cleanup_safety` |

## 3. 验证命令与结果

```powershell
cd D:\SOF\TranscribMmusic
.\.venv\Scripts\python.exe -m py_compile transcription_engine\ab_compare.py `
  transcription_engine\midi_io.py transcription_engine\piano_suite.py `
  transcription_engine\cli.py ui_new_engine.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m transcription_engine piano-benchmark --suite all `
  --output-dir outputs\third_stage_validation_piano
```

- 基线先跑：`141 passed in 49.91s`（干净 `main` @ `c0382fc`）。
- 本轮最终全量结果：**154 passed, 0 failed**（`pytest -q`，49.00 s，含 model、
  benchmark、real_audio 标记的测试）。
- 钢琴专项回归重跑：合成 10 类、真实 3 段分别完成；合成/真实指标仍分开汇总。
  合成组 `off/light/medium` 均未过滤，真实组默认 `light` 仍删除 1 个已匹配真实
  音符、`medium` 删除 3 个（这是冻结的第二阶段规则带来的既有局限，本阶段未改阈值）。
- 重生成的基准文件：
  [合成钢琴结果](benchmarks/piano_synthetic_results.json)、
  [真实钢琴结果](benchmarks/piano_real_results.json)、
  [钢琴专项回归报告](benchmarks/piano_regression_report.md)。

## 4. 原始文件/数据是否被修改

- **没有修改**任何原始音频、标注/标准 MIDI、模型权重、模型许可或数据集夹具。
  真实钢琴夹具的 SHA256 校验全部通过；`raw.mid`/`raw_off.mid` 的不覆盖和
  原始哈希前后一致由测试锁定。
- 修改的是源码、测试、说明文档，以及按新验证逻辑重生成的钢琴基准结果/报告。
  A/B 试听、变体 MIDI、局部切片与 ZIP 属于独立的派生输出，不替换原始输出。

## 5. 已知问题与风险

1. **真实组不是 held-out 测试集**：3 段真实夹具来自 MAESTRO `train` 1 段、
   `validation` 2 段（见 [真实夹具说明](../benchmark_data/piano/real/README.md)）。
   它们用于可复现回归，不能表述为独立留出集或泛化结论；报告和说明已明确标注。
2. **真实组仍存在保守清理误删**：当前冻结规则下默认 `light` 删除 1 个已匹配真实
   音符、`medium` 删除 3 个；不做自动清理阈值优化，避免改变本阶段基线。自动结果
   仍需人工试听和校对。
3. **MIDI 范围限制**：type 2 及 SMPTE 时间基准不支持；CC64 试听按标准 64 阈值
   解释按下/抬起，不模拟半踏板或声学共鸣。
4. **真实数据覆盖有限**：只有 10 类合成钢琴与 3 段真实独奏钢琴，不是商业混音；
   本机未验证 CUDA 推理。完整识别与节拍限制见
   [引擎说明](transcription_engine.md)。
5. **A/B 是额外派生工作**：UI 在当前结果页渲染时生成三份试听和局部切片，长音频
   会增加耗时与磁盘占用；默认的输出保护规则、显式 `--overwrite` 和 UI/CLI 的
   独立 `ab/` 目录避免覆盖原始文件。
