# Benchmark reports

These are copied directly from the local final run of
`transcription_engine.benchmark` on 2026-12-21 (engine 2.0.0-alpha.1).

| Run | Report | JSON |
| --- | --- | --- |
| Synthetic high-accuracy (11 labelled cases, Basic Pitch ONNX, CPU) | [report](synthetic_high_report.md) | [results](synthetic_high_results.json) |
| Synthetic fast (11 labelled cases, built-in CQT harmonic KL-NMF, threshold 0.20) | [report](synthetic_fast_report.md) | [results](synthetic_fast_results.json) |
| Real GuitarSet fixtures (solo + comp, CC BY 4.0, CPU) | [report](real_guitarset_report.md) | [results](real_guitarset_results.json) |

Conventions:

- Note P/R/F1: exact rounded MIDI pitch and absolute onset error ≤ 50 ms,
  one-to-one matching. Offsets are scored separately; matched offsets are not a
  matching constraint.
- `pitch_accuracy` in these files is active-pitch-frame IoU at 10 ms
  (true positives / (TP + FP + FN)). `frame_pitch_f1` is the corresponding
  harmonic mean.
- Beat F1: one-to-one matches within ±70 ms.
- Synthetic cases are additive harmonic mixtures with exact generated labels.
  They verify behaviour/regressions and are not evidence for commercial music.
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
