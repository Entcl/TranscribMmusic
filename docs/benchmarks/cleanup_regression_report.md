# 误识别清理回归报告（2026-12-21，当前代码）

- 引擎：`transcription_engine 2.0.0-alpha.1`，高精度 Basic Pitch ONNX（CPU），
  阈值 0.50，最短音符 50 ms，未量化。
- 数据集：`transcription_engine/synthetic.py` 的 11 个带精确标注的合成场景，
  以及 `benchmark_data/guitarset/` 的 2 个真实 GuitarSet 夹具（CC BY 4.0）。
- 方法：对同一输入分别以 `cleanup_mode=off / light / medium` 运行完整流水线，
  用清理后的音符（`cleaned_notes`，`off` 时为原始 `notes`）计算
  `evaluate_transcription` 的音符 P/R/F1，节拍来自未改动的同一节拍网格。
- 匹配定义与主基准一致：精确取整 MIDI 音高 + 起始误差 ≤ 50 ms 一对一匹配。

## 汇总

| 模式 | 合成 P 均值 | 合成 R 均值 | 合成 F1 均值 | 合成 Beat F1 均值 | GuitarSet solo P/R/F1 | GuitarSet comp P/R/F1 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `off` | 0.9849 | 0.9959 | 0.9902 | 0.9943 | 0.847 / 0.911 / 0.878 | 0.905 / 0.673 / 0.772 |
| `light`（默认） | 0.9849 | 0.9959 | 0.9902 | 0.9943 | 0.857 / 0.911 / 0.883 | 0.905 / 0.673 / 0.772 |
| `medium` | 1.0000 | 0.9959 | 0.9979 | 0.9943 | 0.857 / 0.911 / 0.883 | 0.905 / 0.673 / 0.772 |

- **召回率变化为 0**：两个清理强度在 13 个带标注用例上都没有移除任何与标注
  匹配的真实音符；Beat F1 与 onset 误差和 `off` 完全一致。
- `light` 仅移除 GuitarSet solo 中 1 个无标注额外短音（85 → 84，precision
  0.847 → 0.857），其余场景 0 移除。
- `medium` 共移除 5 个无标注额外音符：GuitarSet solo 1 个、合成
  `polyphonic_counterpoint` 2 个、`reverb_sustain` 1 个、`mixed_instruments` 1 个
  （全部在各自用例中为未匹配到标注的额外检测；其中 GuitarSet solo 的 1 个与
  light 重叠，其余 4 个是 medium 相对 light 额外清理的）。
- 被保留但疑似证据不足的音符只追加 `suspect_*` 诊断标记，不改变音高、时间与
  指标。

## 逐用例明细（清理后指标）

| 用例 | off 音符 | light 前→后 | light 过滤/标记 | light P / R / F1 | medium 前→后 | medium 过滤/标记 | medium P / R / F1 |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `single_melody` | 12 | 12→12 | 0 / 0 | 1.000 / 1.000 / 1.000 | 12→12 | 0 / 0 | 1.000 / 1.000 / 1.000 |
| `piano_chords` | 28 | 28→28 | 0 / 0 | 1.000 / 1.000 / 1.000 | 28→28 | 0 / 0 | 1.000 / 1.000 / 1.000 |
| `bass_with_chords` | 28 | 28→28 | 0 / 0 | 1.000 / 1.000 / 1.000 | 28→28 | 0 / 0 | 1.000 / 1.000 / 1.000 |
| `polyphonic_counterpoint` | 23 | 23→23 | 0 / 2 | 0.913 / 0.955 / 0.933 | 23→21 | 2 / 0 | 1.000 / 0.955 / 0.977 |
| `fast_notes` | 32 | 32→32 | 0 / 0 | 1.000 / 1.000 / 1.000 | 32→32 | 0 / 0 | 1.000 / 1.000 / 1.000 |
| `syncopation` | 12 | 12→12 | 0 / 0 | 1.000 / 1.000 / 1.000 | 12→12 | 0 / 0 | 1.000 / 1.000 / 1.000 |
| `triplets` | 18 | 18→18 | 0 / 0 | 1.000 / 1.000 / 1.000 | 18→18 | 0 / 0 | 1.000 / 1.000 / 1.000 |
| `tempo_ramp` | 30 | 30→30 | 0 / 0 | 1.000 / 1.000 / 1.000 | 30→30 | 0 / 0 | 1.000 / 1.000 / 1.000 |
| `reverb_sustain` | 19 | 19→19 | 0 / 4 | 0.947 / 1.000 / 0.973 | 19→18 | 1 / 3 | 1.000 / 1.000 / 1.000 |
| `mixed_instruments` | 37 | 37→37 | 0 / 3 | 0.973 / 1.000 / 0.986 | 37→36 | 1 / 2 | 1.000 / 1.000 / 1.000 |
| `pickup_melody` | 6 | 6→6 | 0 / 0 | 1.000 / 1.000 / 1.000 | 6→6 | 0 / 0 | 1.000 / 1.000 / 1.000 |
| `guitarset_solo` | 85 | 85→84 | 1 / 0 | 0.857 / 0.911 / 0.883 | 85→84 | 1 / 0 | 0.857 / 0.911 / 0.883 |
| `guitarset_comp` | 148 | 148→148 | 0 / 1 | 0.905 / 0.673 / 0.772 | 148→148 | 0 / 1 | 0.905 / 0.673 / 0.772 |

原始逐用例指标（含 beat F1、onset 误差、过滤/标记数量）保存在
`cleanup_light_regression.json` 与 `cleanup_medium_regression.json`。

## 现有钢琴纯音乐测试音频（256 s）

| 模式 | 清理前 | 清理后 | 过滤 | 疑似标记保留 | raw.mid / 原始 JSON / 节拍 |
| --- | ---: | ---: | ---: | ---: | --- |
| `off` | 637 | 637 | 0 | 0 | 基准 |
| `light`（默认） | 637 | 636 | 1 | 11 | 与 `off` 完全一致 |
| `medium` | 637 | 633 | 4 | 8 | 与 `off` 完全一致 |

默认 `light` 过滤的 1 个音符为 `pitch 62`、`101.022–101.092 s`、
`confidence 0.514` 的 0.070 s `frame_only` 孤立短音（同时命中短时无起音与
低置信度孤立标记）；`medium` 另外过滤 3 个低置信度 `frame_only` 短音和 1 个
临界泛音（下方音 60，2 次谐波，能量比 0.623 对原保留阈值 0.525）。所有被
过滤音符的音高、时间、置信度与原因写入 `cleanup_report.json`。

## 复现命令

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m transcription_engine "outputs\20261221_125657_new_-\input.mp3" `
  --cleanup light --output-dir outputs\piano_cleanup_light
```
