"""Re-download only the bundled GuitarSet members using HTTP Range requests."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parent.parent / "benchmark_data" / "guitarset"
AUDIO_URL = "https://zenodo.org/api/records/3371780/files/audio_mono-mic.zip/content"
ANNOTATION_URL = "https://zenodo.org/api/records/3371780/files/annotation.zip/content"

EXPECTED = {
    "03_BN3-119-G_solo_mic.wav": "363ecc7d9a3817fb48e20a81889021734f6c1070a106131a8c132868a37be057",
    "03_BN3-119-G_comp_mic.wav": "51ab913544b8ec0d01b9b2e5249612197d338367ada41851b679969684f25bce",
    "03_BN3-119-G_solo.jams": "f91f1a7911cbacd32927588060ddbcbed2a25dec1abd09b5e872bef79c3234e4",
    "03_BN3-119-G_comp.jams": "2dfc71e3e33d6d89fd1d7322544395e98664c5889c8fb4dd4f74bb79a65b5346",
}


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    for url, members in (
        (AUDIO_URL, [name for name in EXPECTED if name.endswith(".wav")]),
        (ANNOTATION_URL, [name for name in EXPECTED if name.endswith(".jams")]),
    ):
        with RemoteZip(url) as archive:
            for member in members:
                payload = archive.read(member)
                digest = hashlib.sha256(payload).hexdigest()
                if digest != EXPECTED[member]:
                    raise RuntimeError(f"SHA256 mismatch for {member}: {digest}")
                target = ROOT / member
                target.write_bytes(payload)
                print(f"{member}: {len(payload):,} bytes SHA256 OK")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"GuitarSet fixture download failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
