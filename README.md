# Music Transcriber

[中文说明](README_中文.md) · [补丁说明](README_补丁说明.md)

A local-first Windows app for automatic music transcription. Upload an audio file, run [MuScriptor](https://github.com/muscriptor/muscriptor) on your own machine, and download the resulting MIDI (optionally MusicXML / sheet music) plus logs.

> Auto-transcription is never perfect. Always listen back and proofread the result.

## Features

- Streamlit web UI running entirely on localhost — audio is processed locally, not uploaded to a server.
- MuScriptor models: `small`, `medium` (default), `large`.
- Outputs a `.mid` file, a transcription log, and a `manifest.json`; optionally generates sheet files via MuseScore 4.
- One-click download of all results as a ZIP archive.
- Side-by-side comparison of two MIDI files (pitch + onset matching, no automatic merging).
- Preflight check and auto-repair for the `beat_this` checkpoint, including resumable downloads.
- Defaults to the Hugging Face mirror (`https://hf-mirror.com`) for users in China; honors an existing `HF_ENDPOINT`.

## Requirements

- Windows 10/11 (tested on Windows 11).
- Python 3.11 or 3.12 recommended (Python 3.14.6 also tested).
- NVIDIA GPU with CUDA support. Tested on an RTX 3060 Laptop (6 GB VRAM) with the `medium` model.
- [uv](https://docs.astral.sh/uv/) — install with `winget install --id=astral-sh.uv -e`.
- Built-in `curl.exe` on Windows (needed only for checkpoint repair).
- Optional: [MuseScore 4](https://musescore.org/en/download) if you want sheet music output.

You must accept the model license on the [MuScriptor Hugging Face organization page](https://huggingface.co/organizations/muscriptor) and sign in once before the first download.

## Quick start

Open PowerShell **in the project directory** and run all commands in the same window:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
```

This creates `.venv`, installs the UI dependencies from `requirements.txt`, and checks the MuScriptor CLI. If `uv` was just installed and is not found, reopen PowerShell.

Then double-click `start.bat`, or run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Sign in to Hugging Face once if you have not done so:

```powershell
uvx hf auth login
```

Open the local URL printed by Streamlit (usually `http://localhost:8599`).

### PyCharm

Set `File → Settings → Project → Python Interpreter` to the project interpreter `.venv\Scripts\python.exe`. Do **not** run `app.py` with the plain Python run button — Streamlit apps must be launched through Streamlit. If you see `ModuleNotFoundError: No module named 'streamlit'`, install dependencies into the selected interpreter:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage

1. Upload a WAV/MP3/FLAC/M4A/OGG file (start with a 30–60 second clip).
2. Pick a model. `medium` is the default; `large` is likely to run out of VRAM on a 6 GB GPU.
3. Optionally enable sheet music output (requires MuseScore 4).
4. Click **开始本地高精度转录** and watch the live log.
5. Download the ZIP from the success panel. Results are also stored under `outputs/<timestamp>/`.

The `beat_this` source-separation checkpoint lives at:

```
%USERPROFILE%\.cache\torch\hub\checkpoints\beat_this-final0.ckpt
```

`ensure_beat_this.py` verifies its size (81,058,141 bytes) and ZIP integrity before each run, and resumes a corrupted or partial download with `curl -L -C -`.

## Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit UI and transcription workflow |
| `ensure_beat_this.py` | Checkpoint integrity check / resumable downloader |
| `install.ps1` | Dependency installer |
| `start.bat`, `一键启动.bat`, `pycharm_setup_and_run.bat` | Launch helpers |
| `requirements.txt` | UI Python dependencies |
| `outputs/` | Generated results (local only, excluded from Git) |

## Known limitations

- Windows-oriented scripts and CUDA 12.8 backend (`--torch-backend=cu128`).
- No automatic merging of `small`/`medium` notes; the MIDI comparison tool is informational only.
- Original absolute pitch is preserved; no automatic transposition or A4=440 enforcement.
- First run downloads model weights and can take a while. Subsequent runs use the cache.

## Credits & license

Powered by [MuScriptor](https://github.com/muscriptor/muscriptor). Released under the [Apache License 2.0](LICENSE).
