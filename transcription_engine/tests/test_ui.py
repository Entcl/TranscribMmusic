from __future__ import annotations

import shutil
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import soundfile as sf
from streamlit.testing.v1 import AppTest

from transcription_engine.synthetic import build_case


def test_new_engine_tab_loads_when_legacy_uv_environment_is_missing(project_root):
    with patch("uv_env.find_cached_muscriptor", return_value=None), patch(
        "uv_env.find_uvx", return_value=None
    ):
        at = AppTest.from_file(str(project_root / "app.py"), default_timeout=60).run()
    assert not at.exception, [item.value for item in at.exception]
    assert [tab.label for tab in at.tabs][0] == "✨ 新版多声部引擎（独立）"
    assert any("旧版 MuScriptor 当前不可用" in item.value for item in at.warning)


def test_new_engine_streamlit_tab_runs_and_shows_outputs(project_root, tmp_path):
    case = build_case("pickup_melody")
    audio_path = tmp_path / "pickup.wav"
    sf.write(audio_path, case.audio, case.sample_rate, format="WAV")
    content = audio_path.read_bytes()

    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=180).run()
    assert not at.exception
    assert [tab.label for tab in at.tabs][:2] == [
        "✨ 新版多声部引擎（独立）",
        "🎧 旧版 MuScriptor",
    ]
    uploader = next(widget for widget in at.file_uploader if widget.key == "new_engine_audio")
    uploader.upload("pickup.wav", content, "audio/wav")
    at.run()
    assert not at.exception
    start = at.button(key="new_engine_start")
    assert start.disabled is False

    at.radio(key="new_engine_mode").set_value("快速（内置谐波 NMF）")
    at.run()
    # The fast-mode warning reminds users to lower the neural threshold.
    assert any("快速 CQT" in warning.value for warning in at.warning)
    at.slider(key="new_engine_threshold").set_value(0.2)
    at.run()
    at.button(key="new_engine_start").click()
    at.run()
    assert not at.exception, [item.value for item in at.exception]
    assert not at.error, [item.value for item in at.error]
    task_text = at.session_state["new_engine_last_task"]
    task = Path(task_text)
    try:
        assert (task / "score" / "raw.mid").is_file()
        assert (task / "score" / "result.json").is_file()
        assert (task / "engine_results.zip").is_file()
        assert (task / "score" / "notes_raw.json").is_file()
        assert any("新版独立引擎扒谱完成" in item.label for item in at.status)
        assert len(at.download_button) >= 2
    finally:
        if task.exists() and str(task.resolve()).startswith(str((project_root / "outputs").resolve())):
            shutil.rmtree(task, ignore_errors=True)
