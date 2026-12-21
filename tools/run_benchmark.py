"""Convenience wrapper: run the packaged labelled benchmark CLI."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python tools/run_benchmark.py` from an arbitrary working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transcription_engine.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main(["benchmark", *sys.argv[1:]]))
