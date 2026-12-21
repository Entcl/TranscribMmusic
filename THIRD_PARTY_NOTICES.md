# Third-party notices and data provenance

This file records the external models, data and runtime libraries used by the
new `transcription_engine` path. It is not legal advice.

## Model: Spotify Basic Pitch ICASSP 2022 NMP (ONNX)

- Project: <https://github.com/spotify/basic-pitch>, release `v0.4.0`.
- License: **Apache License 2.0** (the model file is shipped inside the
  repository/wheel under the same repository license).
- File: `models/basic_pitch_icassp2022_onnx/nmp.onnx`
- Size: **230,444 bytes**
- SHA256: `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`
- Upstream URLs:
  - `https://raw.githubusercontent.com/spotify/basic-pitch/v0.4.0/basic_pitch/saved_models/icassp_2022/nmp.onnx`
  - `https://cdn.jsdelivr.net/gh/spotify/basic-pitch@v0.4.0/basic_pitch/saved_models/icassp_2022/nmp.onnx`
- License copy: `models/basic_pitch_icassp2022_onnx/LICENSE.BasicPitch.txt`
- Paper: Bittner et al., *A Lightweight Instrument-Agnostic Model for
  Polyphonic Note Transcription and Multipitch Estimation*, ICASSP 2022.
- Important limitation from the official README: Basic Pitch supports
  polyphonic instruments/multipitch, but **works best on one instrument at a
  time**. It is not an instrument/source separator.

The TensorFlow, CoreML and TFLite serializations are not required by this
project; only the official ONNX serialization is downloaded and verified.
No code from the Basic Pitch Python package is imported at runtime.

## Real evaluation data: GuitarSet

- Dataset: GuitarSet (Xi et al., ISMIR 2018), Zenodo record
  <https://zenodo.org/records/3371780>.
- License: **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
- Bundled unmodified members of `audio_mono-mic.zip` and `annotation.zip`:
  - `03_BN3-119-G_solo_mic.wav` — 2,845,658 bytes — SHA256
    `363ecc7d9a3817fb48e20a81889021734f6c1070a106131a8c132868a37be057`
  - `03_BN3-119-G_solo.jams` — 736,238 bytes — SHA256
    `f91f1a7911cbacd32927588060ddbcbed2a25dec1abd09b5e872bef79c3234e4`
  - `03_BN3-119-G_comp_mic.wav` — 2,845,658 bytes — SHA256
    `51ab913544b8ec0d01b9b2e5249612197d338367ada41851b679969684f25bce`
  - `03_BN3-119-G_comp.jams` — 1,812,284 bytes — SHA256
    `2dfc71e3e33d6d89fd1d7322544395e98664c5889c8fb4dd4f74bb79a65b5346`
- See `benchmark_data/guitarset/README.md` for exact archive URLs and
  attribution.

## Real piano evaluation data: MAESTRO v3.0.0 audio/MIDI + ASAP annotations

- Audio and performance MIDI: MAESTRO v3.0.0 (Hawthorne et al., ICLR 2019),
  <https://magenta.tensorflow.org/datasets/maestro>; objects from
  `https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/`.
- ASAP performance MIDI and human performance-beat annotations: ASAP
  (Foscarin et al., ISMIR 2020),
  <https://github.com/fosfrancesco/asap-dataset>.
- License: **Creative Commons Attribution-NonCommercial-ShareAlike 4.0
  International (CC BY-NC-SA 4.0)**,
  <https://creativecommons.org/licenses/by-nc-sa/4.0/>.
- Bundled under `benchmark_data/piano/real/` only as non-commercial
  research/regression fixtures; not used for training, inference weights or
  shipped app runtime. The three WAV fixtures are mono 22,050 Hz PCM16
  downmix/resamples of the original MAESTRO stereo 44.1 kHz members, with no
  trim or time shift (original member names and SHA256 are in
  `benchmark_data/piano/real/manifest.json`). The three `*.mid` files are
  unmodified ASAP performance MIDI annotations. Beat lists are ASAP
  `performance_beats` values for those performances.
- Files and per-fixture provenance: `benchmark_data/piano/real/README.md` and
  `benchmark_data/piano/real/manifest.json`.

## Runtime dependencies (checked from installed package metadata)

| Package | Tested version | License |
| --- | ---: | --- |
| numpy | 2.5.5 | BSD-3-Clause (with bundled permissive components) |
| scipy | 1.18.1 | BSD-3-Clause |
| librosa | 1.1.0 | ISC |
| soundfile | 0.14.0 | BSD-3-Clause |
| onnxruntime | 1.32.0 (CPU) | MIT |
| mido | 1.3.3 | MIT |
| pretty_midi | 0.2.11.post0 | MIT |
| pandas | 2.3.3 | BSD-3-Clause |
| streamlit | 1.67.0 | Apache-2.0 |
| psutil | 7.2.2 | BSD-3-Clause |
| pytest | 9.2.0 | MIT |

Transitive dependencies include numba (BSD), llvmlite (BSD-2-Clause),
scikit-learn (BSD-3-Clause), joblib (BSD-3-Clause), soxr
(LGPL-2.1-or-later), protobuf (BSD-3-Clause) and flatbuffers (Apache-2.0).
Their installed metadata remains the authoritative record for the exact
environment. `remotezip` (MIT) is used only by the optional fixture-fetch
tool and is not a runtime dependency.
