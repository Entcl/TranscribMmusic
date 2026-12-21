# Real piano regression fixtures (MAESTRO v3.0.0 + ASAP annotations)

These three real solo-piano performances make the real-recording part of the
piano regression reproducible without a multi-gigabyte download.  They are
**not** synthetic, are **not** used by the transcription pipeline for training
or inference, and their metrics are **never** averaged with the synthetic
piano group.

They are regression fixtures from MAESTRO `train` (1 performance) and
`validation` (2 performances); they are **not an independent held-out test
split**.  Do not present the real-group numbers as held-out generalization.
The loader verifies each bundled audio/MIDI SHA256 and byte count against
`manifest.json`.

## Source, license and modification

- Audio and performance MIDI: **MAESTRO v3.0.0**
  (Hawthorne et al., "Enabling Factorized Piano Music Modeling and Generation
  with the MAESTRO Dataset", ICLR 2019),
  <https://magenta.tensorflow.org/datasets/maestro>.
  Public object storage:
  `gs://magentadata/datasets/maestro/v3.0.0/` (Google Cloud Storage).
- Score/performance annotations and human beat positions: **ASAP**
  (Foscarin et al., "ASAP: A Dataset of Aligned Scores and Performances for
  Piano Transcription", ISMIR 2020),
  <https://github.com/fosfrancesco/asap-dataset>.
  The performance MIDI files (`*.mid`) are unmodified ASAP
  `midi_performance` members; the beat lists in `manifest.json` are the ASAP
  `asap_annotations.json` `performance_beats` values for those performance
  MIDI paths.
- License for both MAESTRO and ASAP: **CC BY-NC-SA 4.0**
  <https://creativecommons.org/licenses/by-nc-sa/4.0/>.
  These files are included only as non-commercial research/test fixtures and
  remain under that license; they are not relicensed by the project's
  Apache-2.0 license.
- Audio conversion applied for compact fixtures: original MAESTRO 44.1 kHz
  stereo PCM16 WAV members were downmixed to mono and resampled to 22,050 Hz
  PCM16 WAV.  No trimming, time shift or gain change was applied.  Original
  member names and SHA256 hashes are preserved in `manifest.json`.

## Fixtures

| Local name | Composer / piece | MAESTRO split | Original duration | Label notes | ASAP beats | CC64 events |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `maestro_liszt_transcendental_etude_no1` | Liszt — Transcendental Etude No. 1 “Preludio” | validation | 46.160 s | 629 | 92 | 517 |
| `maestro_chopin_etude_op10_no2` | Chopin — Etude Op. 10 No. 2 in A Minor | train | 71.726 s | 1391 | 193 | 650 |
| `maestro_schubert_moment_musical_no3` | Schubert — Moment musical No. 3 in F Minor | validation | 107.156 s | 1034 | 155 | 1801 |

Note labels for evaluation are parsed from the bundled standard MIDI files
(`note_on`/`note_off` key durations and velocities; repeated pitch/channel
notes paired FIFO).  **Offset ground truth is MIDI key release (`note_off`)**;
the sustain-pedal CC64 events also included in the MIDI mean acoustic ringing
can continue after note_off, which naturally contributes to offset error on
pedalled passages.  Beat F1 uses the ASAP human `performance_beats` list
(including the directory's annotated `bR`/pickup positions) with the shared
±70 ms one-to-one tolerance.

## Files

- `manifest.json` — provenance, beat/downbeat lists, license attribution and
  SHA256 for each original/converted audio and MIDI file.
- `*.wav` — compact mono 22,050 Hz PCM16 conversion of the MAESTRO audio
  members listed in the manifest.
- `*.mid` — unmodified ASAP performance MIDI annotation with notes, velocities
  and CC64 pedal events.

The fixture-building download is intentionally not part of normal test runs;
the checked-in files above and their hashes in `manifest.json` are sufficient
for fully offline reproduction of the real piano benchmark.
