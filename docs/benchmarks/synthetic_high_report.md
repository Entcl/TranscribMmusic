# 新多声部引擎：合成标注基准结果

- 生成时间：2026-12-21T06:25:37+08:00
- 引擎版本：2.0.0-alpha.1
- 平台：Windows-11-10.0.26300-SP0
- 用例数：11

> 这些是带有精确标注的加性谐波合成音频，仅用于验证实现和回归。
> 它们不能证明商业录音或密集真实混音上的准确率。

| 用例 | 音符 P | 音符 R | 音符 F1 | 音高帧 IoU | Onset 平均误差 ms | Offset 平均误差 ms | Beat F1 | 耗时 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单音旋律 (`single_melody`) | 1.000 | 1.000 | 1.000 | 0.975 | 8.9 | 12.9 | 1.000 | 1.50 |
| 钢琴和弦 (`piano_chords`) | 1.000 | 1.000 | 1.000 | 0.979 | 3.4 | 15.8 | 1.000 | 0.37 |
| 低音加右手和弦 (`bass_with_chords`) | 1.000 | 1.000 | 1.000 | 0.916 | 3.5 | 48.0 | 1.000 | 0.38 |
| 多声部复调 (`polyphonic_counterpoint`) | 0.913 | 0.955 | 0.933 | 0.889 | 9.5 | 51.9 | 1.000 | 0.41 |
| 快速音符 (`fast_notes`) | 1.000 | 1.000 | 1.000 | 0.844 | 10.4 | 5.1 | 1.000 | 0.39 |
| 切分音 (`syncopation`) | 1.000 | 1.000 | 1.000 | 0.913 | 10.8 | 8.3 | 1.000 | 0.37 |
| 三连音 (`triplets`) | 1.000 | 1.000 | 1.000 | 0.897 | 9.4 | 9.1 | 1.000 | 0.38 |
| 速度变化（渐快） (`tempo_ramp`) | 1.000 | 1.000 | 1.000 | 0.916 | 8.6 | 13.2 | 0.938 | 0.48 |
| 长延音与混响 (`reverb_sustain`) | 0.947 | 1.000 | 0.973 | 0.917 | 2.6 | 94.7 | 1.000 | 0.44 |
| 不同乐器混合 (`mixed_instruments`) | 0.973 | 1.000 | 0.986 | 0.911 | 3.0 | 20.0 | 1.000 | 0.40 |
| 弱起 (`pickup_melody`) | 1.000 | 1.000 | 1.000 | 0.984 | 8.9 | 8.9 | 1.000 | 0.37 |

音符 P/R/F1 采用精确 MIDI 音高 + 起始时间误差 ≤ 50 ms 的一对一匹配；结束时间误差单独统计。音高帧 IoU 是 10 ms 网格上的活动音高帧交并比。

## 汇总

- `note_precision`：均值 0.9849，中位数 1.0000，范围 0.9130–1.0000
- `note_recall`：均值 0.9959，中位数 1.0000，范围 0.9546–1.0000
- `note_f1`：均值 0.9902，中位数 1.0000，范围 0.9333–1.0000
- `pitch_accuracy`：均值 0.9218，中位数 0.9156，范围 0.8437–0.9841
- `frame_pitch_f1`：均值 0.9588，中位数 0.9559，范围 0.9152–0.9920
- `onset_error_ms_mean`：均值 7.1819，中位数 8.8850，范围 2.6010–10.8370
- `offset_error_ms_mean`：均值 26.1805，中位数 13.2430，范围 5.1220–94.6920
- `beat_f1`：均值 0.9943，中位数 1.0000，范围 0.9375–1.0000
- `beat_mean_abs_error_ms`：均值 7.3182，中位数 8.8210，范围 0.9930–11.9430

## 配置与硬件

```json
{
  "base_config": {
    "mode": "high_accuracy",
    "polyphonic": true,
    "source_separation": false,
    "beat_mode": "auto",
    "manual_bpm": null,
    "quantization": "off",
    "rhythm_grid": "auto",
    "pitch_confidence_threshold": 0.5,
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
      "available_mb": 39020.2
    },
    "cuda": {
      "gpus": [
        {
          "name": "NVIDIA GeForce RTX 3060 Laptop GPU",
          "memory_total_mb": 6144.0,
          "memory_free_mb": 722.0,
          "memory_used_mb": 5273.0,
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
