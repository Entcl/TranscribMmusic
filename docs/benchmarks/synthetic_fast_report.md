# 新多声部引擎：合成标注基准结果

- 生成时间：2026-12-21T06:25:44+08:00
- 引擎版本：2.0.0-alpha.1
- 平台：Windows-11-10.0.26300-SP0
- 用例数：11

> 这些是带有精确标注的加性谐波合成音频，仅用于验证实现和回归。
> 它们不能证明商业录音或密集真实混音上的准确率。

| 用例 | 音符 P | 音符 R | 音符 F1 | 音高帧 IoU | Onset 平均误差 ms | Offset 平均误差 ms | Beat F1 | 耗时 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单音旋律 (`single_melody`) | 1.000 | 1.000 | 1.000 | 0.946 | 11.9 | 25.3 | 1.000 | 0.33 |
| 钢琴和弦 (`piano_chords`) | 0.933 | 1.000 | 0.966 | 0.913 | 8.9 | 29.7 | 1.000 | 0.32 |
| 低音加右手和弦 (`bass_with_chords`) | 0.654 | 0.607 | 0.630 | 0.504 | 13.2 | 120.7 | 1.000 | 0.32 |
| 多声部复调 (`polyphonic_counterpoint`) | 0.759 | 1.000 | 0.863 | 0.872 | 9.6 | 63.7 | 1.000 | 0.32 |
| 快速音符 (`fast_notes`) | 0.941 | 1.000 | 0.970 | 0.746 | 10.4 | 12.0 | 1.000 | 0.31 |
| 切分音 (`syncopation`) | 0.333 | 1.000 | 0.500 | 0.323 | 10.8 | 9.5 | 1.000 | 0.38 |
| 三连音 (`triplets`) | 1.000 | 1.000 | 1.000 | 0.800 | 10.3 | 20.8 | 1.000 | 0.32 |
| 速度变化（渐快） (`tempo_ramp`) | 0.968 | 1.000 | 0.984 | 0.886 | 10.5 | 17.2 | 0.938 | 0.40 |
| 长延音与混响 (`reverb_sustain`) | 0.619 | 0.722 | 0.667 | 0.558 | 4.8 | 336.4 | 1.000 | 0.34 |
| 不同乐器混合 (`mixed_instruments`) | 0.750 | 0.583 | 0.656 | 0.546 | 13.7 | 48.5 | 1.000 | 0.35 |
| 弱起 (`pickup_melody`) | 1.000 | 1.000 | 1.000 | 0.946 | 8.9 | 29.7 | 1.000 | 0.28 |

音符 P/R/F1 采用精确 MIDI 音高 + 起始时间误差 ≤ 50 ms 的一对一匹配；结束时间误差单独统计。音高帧 IoU 是 10 ms 网格上的活动音高帧交并比。

## 汇总

- `note_precision`：均值 0.8143，中位数 0.9333，范围 0.3333–1.0000
- `note_recall`：均值 0.9012，中位数 1.0000，范围 0.5833–1.0000
- `note_f1`：均值 0.8395，中位数 0.9655，范围 0.5000–1.0000
- `pitch_accuracy`：均值 0.7309，中位数 0.8000，范围 0.3232–0.9461
- `frame_pitch_f1`：均值 0.8268，中位数 0.8889，范围 0.4885–0.9723
- `onset_error_ms_mean`：均值 10.2708，中位数 10.4020，范围 4.7510–13.6550
- `offset_error_ms_mean`：均值 64.8670，中位数 29.7040，范围 9.4570–336.4000
- `beat_f1`：均值 0.9943，中位数 1.0000，范围 0.9375–1.0000
- `beat_mean_abs_error_ms`：均值 7.3182，中位数 8.8210，范围 0.9930–11.9430

## 配置与硬件

```json
{
  "base_config": {
    "mode": "fast",
    "polyphonic": true,
    "source_separation": false,
    "beat_mode": "auto",
    "manual_bpm": null,
    "quantization": "off",
    "rhythm_grid": "auto",
    "pitch_confidence_threshold": 0.2,
    "min_note_duration_s": 0.05,
    "voice_count": null,
    "device": "auto",
    "model_dir": null,
    "download_timeout_s": 900.0,
    "onset_snap_tolerance_s": 0.035,
    "batch_size": 4,
    "allow_frame_only_notes": true,
    "max_audio_seconds": null,
    "ensure_model": true
  },
  "hardware": {
    "platform": "Windows-11-10.0.26300-SP0",
    "python": "3.13.18",
    "cpu_count": 16,
    "memory": {
      "total_mb": 64926.0,
      "available_mb": 39010.5
    },
    "cuda": {
      "gpus": [
        {
          "name": "NVIDIA GeForce RTX 3060 Laptop GPU",
          "memory_total_mb": 6144.0,
          "memory_free_mb": 704.0,
          "memory_used_mb": 5291.0,
          "driver": "621.47"
        }
      ]
    },
    "versions": {
      "numpy": "2.5.5",
      "scipy": "1.18.1",
      "librosa": "1.1.0",
      "soundfile": "0.14.0",
      "onnxruntime": "1.32.0",
      "onnxruntime-gpu": null,
      "mido": "1.3.3",
      "pretty_midi": "0.2.11.post0",
      "torch": null,
      "psutil": "7.2.2"
    }
  }
}
```
