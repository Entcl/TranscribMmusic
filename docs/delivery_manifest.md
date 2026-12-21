# 本轮交付清单（2026-12-21）

## 本次实际修改的既有文件

- `.gitignore`：忽略新引擎输出、基准输出和未完成的模型文件。
- `README.md`：新增新版引擎入口、安装命令、实测结果与限制。
- `app.py`：保留旧页，新增第一个标签页 `✨ 新版多声部引擎（独立）`；旧版
  MuScriptor 标签页仍在第二个标签页。
- `install.ps1`：追加安装 `requirements_transcription.txt`。
- `一键启动.bat`：启动前检查新版依赖；缺少 uv 时仅警告旧版不可用，不再阻止
  新版引擎启动。

`uv_env.py`、`research/` 等在本轮开始前就已有工作区改动，本轮没有改动它们。
未提交 commit、未推送远端，`main` 的 HEAD 仍是 `1e92e18`。

## 新增核心代码（`transcription_engine/`）

- `__init__.py`, `__main__.py`, `config.py`, `models.py`, `errors.py`, `diagnostics.py`
- `audio_loader.py`, `preprocessing.py`, `separation.py`
- `polyphonic_analysis.py`, `pitch_detection.py`, `note_detection.py`
- `onset_detection.py`, `beat_tracking.py`, `event_fusion.py`, `voice_assignment.py`
- `quantization.py`, `midi_export.py`, `midi_validation.py`
- `model_manager.py`, `pipeline.py`
- `evaluation.py`, `synthetic.py`, `reference_data.py`, `benchmark.py`, `cli.py`

## 新增界面/模型/数据/文档工具

- `ui_new_engine.py`
- `models/basic_pitch_icassp2022_onnx/nmp.onnx`、README、Apache-2.0 LICENSE
- `benchmark_data/guitarset/`：2 段真实音频 + 2 份 JAMS + README（CC BY 4.0）
- `tools/run_benchmark.py`, `tools/fetch_guitarset_fixture.py`
- `requirements_transcription.txt`, `pytest.ini`, `THIRD_PARTY_NOTICES.md`
- `docs/transcription_engine.md`, `docs/benchmarks/`（三套报告）

## 新增自动测试（`transcription_engine/tests/`）

- `test_contracts.py`, `test_audio_preprocessing.py`, `test_separation.py`
- `test_model_manager.py`, `test_rhythm.py`, `test_quantization.py`
- `test_midi_export_validation.py`, `test_note_polyphony.py`
- `test_fusion_voice.py`, `test_pitch_backends.py`, `test_pipeline_cli.py`
- `test_evaluation_benchmark.py`, `test_diagnostics.py`, `test_ui.py`
- `conftest.py`, `__init__.py`

## 复现命令

```powershell
cd D:\SOF\TranscribMmusic
.\.venv\Scripts\python.exe -m pip install -r requirements_transcription.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m transcription_engine models verify
.\.venv\Scripts\python.exe -m transcription_engine benchmark --suite all `
  --output-dir outputs\benchmark_final
.\.venv\Scripts\python.exe -m streamlit run app.py
```

本轮最终测试：**105 passed**（约 23 秒）。最后生成的合成/真实报告位于
`docs/benchmarks/`，原始输出在本地 `outputs/benchmark_final/`（已 gitignore）。
