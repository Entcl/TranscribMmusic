# GuitarSet real labelled evaluation fixtures

These four unmodified files are extracted, one member each, from the official
GuitarSet v1.1.0 archives on Zenodo. They are bundled only to make the real
evaluation reproducible with a small download. They are **not** part of the
training or inference paths.

- Dataset: GuitarSet, Xi et al., ISMIR 2018
- Record: <https://zenodo.org/records/3371780>
- License: **CC BY 4.0** — <https://creativecommons.org/licenses/by/4.0/>
- Track: `03_BN3-119-G`, 32.2632 s, annotated tempo 119 BPM
- Archives:
  - <https://zenodo.org/api/records/3371780/files/audio_mono-mic.zip/content>
  - <https://zenodo.org/api/records/3371780/files/annotation.zip/content>

| Local file | Archive member | Bytes | SHA256 |
| --- | --- | ---: | --- |
| `03_BN3-119-G_solo_mic.wav` | `03_BN3-119-G_solo_mic.wav` | 2,845,658 | `363ecc7d9a3817fb48e20a81889021734f6c1070a106131a8c132868a37be057` |
| `03_BN3-119-G_solo.jams` | `03_BN3-119-G_solo.jams` | 736,238 | `f91f1a7911cbacd32927588060ddbcbed2a25dec1abd09b5e872bef79c3234e4` |
| `03_BN3-119-G_comp_mic.wav` | `03_BN3-119-G_comp_mic.wav` | 2,845,658 | `51ab913544b8ec0d01b9b2e5249612197d338367ada41851b679969684f25bce` |
| `03_BN3-119-G_comp.jams` | `03_BN3-119-G_comp.jams` | 1,812,284 | `2dfc71e3e33d6d89fd1d7322544395e98664c5889c8fb4dd4f74bb79a65b5346` |

`solo` has 79 JAMS `note_midi` events; `comp` has 199 across the active guitar
strings. Ground truth used by the evaluator is solely the JAMS `note_midi`
(rounded to the nearest MIDI key) and `beat_position` annotations. JAMS pitch
contours and chords are not used for note scoring.

To re-fetch only these members without downloading the full archives, install
the optional dev tool and run:

```powershell
.\.venv\Scripts\python.exe -m pip install "remotezip>=0.12,<1"
.\.venv\Scripts\python.exe tools\fetch_guitarset_fixture.py
```

GuitarSet is acoustic guitar, not a dense commercial multitrack mix. Results
on it are evidence for a real recording with human annotations, not a claim
about all music.
