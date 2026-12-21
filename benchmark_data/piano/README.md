# Piano regression test data (synthetic + real, kept separate)

This directory backs the Phase-3 piano-specific regression suite
(`transcription_engine/piano_suite.py`).  It contains two **separate** groups;
the benchmark runner never pools their metrics into one average.

| Group | Directory | Data kind | Labels | License |
| --- | --- | --- | --- | --- |
| Synthetic piano cases (10 categories) | `synthetic/` | deterministic additive-piano synthesis generated in code | exact generated labels, also written as standard MIDI annotations | generated locally, no external data |
| Real piano recordings (3 performances) | `real/` | real solo piano audio from MAESTRO v3.0.0 | ASAP standard MIDI performance annotations + ASAP human performance beat annotations | **CC BY-NC-SA 4.0** |

The two groups are not interchangeable evidence:

- The synthetic group covers all ten requested musical situations under
  controlled conditions (single-note melody, block chords, arpeggios, dense
  polyphony, soft notes, fast ornaments, sustain pedal, long notes overlapping
  neighbours, dynamics and irregular rhythm).  It verifies implementation and
  cleanup safety, not real-world accuracy.
- The real group verifies behaviour on actual acoustic piano recordings with
  human performance MIDI/beat annotations.  It is non-commercial licensed test
  data only; it is not used for training, inference weights or app assets.
  Its three bundled performances come from MAESTRO `train` (1) and
  `validation` (2); they are reproducible regression fixtures, **not an
  independent held-out test split**.

## Synthetic group

`synthetic/manifest.json` lists the ten cases, their SHA256 hashes, labels
JSON and standard MIDI annotation files.  The audio is not committed (it is
large and fully deterministic); regenerate it with `build_piano_case(name)`
or by running:

```powershell
.\.venv\Scripts\python.exe -m transcription_engine piano-benchmark --suite synthetic --output-dir outputs\piano_regression
```

The MIDI annotation files use a fixed 120 BPM / 480 PPQ time base so ticks
reproduce the generated seconds exactly.  The sustain-pedal case includes
CC64 down/up events (values 127/0); its labels keep the standard MIDI key
duration, while the audio models acoustic ringing until pedal-up.

## Real group

See `real/README.md` and `real/manifest.json` for per-file provenance,
source members, license attribution and SHA256 hashes.  The real group is
excluded from the shipped application runtime and is only referenced by the
piano benchmark and its tests.  Loading a fixture verifies the actual
audio/MIDI SHA256 and byte counts against the manifest.
