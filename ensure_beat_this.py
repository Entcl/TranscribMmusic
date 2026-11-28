from __future__ import annotations
import os
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"

import shutil, subprocess, sys, time, zipfile
from pathlib import Path

URL = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"
EXPECTED_SIZE = 81_058_141
TARGET = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "beat_this-final0.ckpt"

def valid_checkpoint(path):
    if not path.exists():
        return False, "file missing"
    size = path.stat().st_size
    if size != EXPECTED_SIZE:
        return False, f"size mismatch: {size:,}/{EXPECTED_SIZE:,} bytes"
    try:
        if not zipfile.is_zipfile(path):
            return False, "not a valid ZIP/PyTorch checkpoint"
        with zipfile.ZipFile(path) as zf:
            bad = zf.testzip()
            if bad:
                return False, f"ZIP CRC failed: {bad}"
    except Exception as exc:
        return False, f"checkpoint validation error: {exc}"
    return True, "size and ZIP CRC checks passed"

def ensure_checkpoint(max_attempts=40):
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    ok, reason = valid_checkpoint(TARGET)
    if ok:
        print(f"[beat_this] cached checkpoint OK: {reason}", flush=True)
        return
    print(f"[beat_this] checkpoint needs download/repair: {reason}", flush=True)
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("curl.exe not found in PATH")
    for attempt in range(1, max_attempts + 1):
        if TARGET.exists() and TARGET.stat().st_size > EXPECTED_SIZE:
            TARGET.unlink()
        current = TARGET.stat().st_size if TARGET.exists() else 0
        print(f"[beat_this] attempt {attempt}/{max_attempts}; {current:,}/{EXPECTED_SIZE:,} bytes", flush=True)
        cmd = [curl, "-L", "--fail", "--silent", "--show-error",
               "--retry", "2", "--retry-all-errors", "--retry-delay", "2",
               "-C", "-", "--max-time", "180", "-o", str(TARGET), URL]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if result.returncode:
                print(f"[beat_this] curl exit {result.returncode}: {(result.stderr or '')[-400:]}", flush=True)
            ok, reason = valid_checkpoint(TARGET)
            if ok:
                print(f"[beat_this] download OK: {reason}", flush=True)
                return
            print(f"[beat_this] incomplete: {reason}", flush=True)
            current = TARGET.stat().st_size if TARGET.exists() else 0
            if current >= EXPECTED_SIZE:
                TARGET.unlink(missing_ok=True)
        except KeyboardInterrupt:
            print("[beat_this] interrupted; partial file kept for resume", flush=True)
            raise
        except Exception as exc:
            print(f"[beat_this] download error: {exc}", flush=True)
        time.sleep(min(5 + attempt, 30))
    raise RuntimeError(f"checkpoint not complete after {max_attempts} attempts: {TARGET}")

if __name__ == "__main__":
    try:
        ensure_checkpoint()
    except Exception as exc:
        print(f"[beat_this] ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
