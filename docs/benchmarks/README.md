# Benchmark reports

These are copied directly from the local final run of
`transcription_engine.benchmark` on 2026-12-21 (engine 2.0.0-alpha.1).

| Run | Report | JSON |
| --- | --- | --- |
| Synthetic high-accuracy (11 labelled cases, Basic Pitch ONNX, CPU) | [report](synthetic_high_report.md) | [results](synthetic_high_results.json) |
| Synthetic fast (11 labelled cases, built-in CQT harmonic KL-NMF, threshold 0.20) | [report](synthetic_fast_report.md) | [results](synthetic_fast_results.json) |
| Real GuitarSet fixtures (solo + comp, CC BY 4.0, CPU) | [report](real_guitarset_report.md) | [results](real_guitarset_results.json) |
| 误识别清理回归 (`off/light/medium`，11 合成 + 2 真实夹具) | [report](cleanup_regression_report.md) | [light](cleanup_light_regression.json) · [medium](cleanup_medium_regression.json) |
| 钢琴专项回归（合成 10 类 + 真实 MAESTRO/ASAP 3 段，分组统计、不混算） | [report](piano_regression_report.md) | [合成](piano_synthetic_results.json) · [真实](piano_real_results.json) |
| 清理 A/B 示例（现有 256 s 钢琴音频，原始 637 / light 636 / medium 633 音符，含被过滤音符与局部试听清单） | —（见 [transcription_engine.md](../transcription_engine.md) §1.7） | [A/B JSON](cleanup_ab_piano_256s_example.json) |
| 第四阶段第二项首步：真实钢琴短音/内声部局部证据优化（完整三模式基线对比、分层 Recall、误检/漏检案例与失败消融；仅真实组） | [report](piano_stage4_task2_optimization_report.md) | [JSON](piano_stage4_task2_optimization.json) |

Conventions:

- Note P/R/F1: exact rounded MIDI pitch and absolute onset error ≤ 50 ms,
  one-to-one matching. Offsets are scored separately; matched offsets are not a
  matching constraint.
- `pitch_accuracy` in these files is active-pitch-frame IoU at 10 ms
  (true positives / (TP + FP + FN)). `frame_pitch_f1` is the corresponding
  harmonic mean.
- Beat F1: one-to-one matches within ±70 ms.
- Piano synthetic cases: deterministic additive-piano synthesis generated in
  `transcription_engine/piano_suite.py` with exact labels and committed
  standard MIDI annotations under `benchmark_data/piano/synthetic/`. Piano
  real fixtures: three MAESTRO v3.0.0 real solo-piano recordings with ASAP
  performance MIDI/beat annotations (CC BY-NC-SA 4.0) under
  `benchmark_data/piano/real/`. They come from the MAESTRO train (1) and
  validation (2) recordings — **not an independent held-out test split**.
  The piano report also records the actual run configuration/case count and
  verifies fixture SHA256/byte counts.  The piano report **never averages synthetic
  and real groups together**; each group has its own summary and tables.
- The A/B example JSON was produced by `python -m transcription_engine ab`
  on the local 256 s piano upload; MIDI/rendered WAV/clip paths in the JSON
  refer to the local run, while the report statistics and filtered-note
  reasons are portable evidence.
- Synthetic cases are additive harmonic mixtures with exact generated labels.
  They verify behaviour/regressions and are not evidence for commercial music.
- The Stage 4 Task 2 optimization report uses the same three real piano fixtures
  and the unchanged official 50 ms matching rule. It compares the latest
  `main` baseline with one short-local-evidence decoder step, keeps
  off/light/medium cleanup semantics unchanged, and records the rejected
  re-attack-guard experiment separately. Its JSON embeds the baseline and
  optimized snapshots, matched pairs, extra notes and cases for audit.
- The real fixtures are official GuitarSet acoustic guitar recordings with
  human JAMS annotations (solo: 79 notes; comp: 199 notes). The comp session is
  real chordal polyphony, not a dense multi-instrument commercial mix.
- Every per-case record includes configuration, pitch backend, elapsed time,
  stage timings, output paths, warnings, nvidia-smi system snapshots and
  results. GPU "used" readings include other system processes; the tested
  onnxruntime provider was CPU only, so these are **not** engine GPU peak
  measurements.

Raw per-case MIDI/CSV/JSON outputs from the final run remain under
`outputs/benchmark_final/` locally (gitignored). Re-run with:

```powershell
.\.venv\Scripts\python.exe -m transcription_engine benchmark --suite all `
  --output-dir outputs\benchmark_final
```
