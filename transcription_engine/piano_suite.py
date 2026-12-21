"""Piano-specific labelled regression suite and runner.

Two data groups are kept strictly separate in every result and report:

* ``synthetic``: ten deterministic additive-piano cases with exact generated
  labels, each also written as a standard MIDI annotation file;
* ``real``: three real MAESTRO v3.0.0 piano recordings with their standard
  MIDI performance annotations and human ASAP beat annotations.

No average ever mixes these two groups.  Existing recognition/cleanup logic is
reused unchanged: each case is transcribed once and the off/light/medium
variants are obtained from that same run through the A/B module.
"""

from __future__ import annotations

import csv
import io
import json
import math
import platform
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import mido
import numpy as np
import soundfile as sf

from . import __version__
from .ab_compare import (
    AB_MODES,
    compute_cleanup_variants,
    pitch_to_name,
    summarize_notes,
)
from .benchmark import _mismatch_examples
from .config import RecognitionMode, TranscriptionConfig
from .diagnostics import atomic_write_text, hardware_snapshot, utc_now_iso, write_json
from .evaluation import _matched_pairs, evaluate_transcription, round_metrics
from .midi_io import read_midi_file
from .models import NoteEvent
from .pipeline import run_pipeline
from .synthetic import DEFAULT_SR, render_notes

PIANO_LICENSE_REAL = "CC BY-NC-SA 4.0"
PIANO_ATTRIBUTION_REAL = (
    "Real piano audio and performance MIDI from MAESTRO v3.0.0 "
    "(Hawthorne et al., ICLR 2019), CC BY-NC-SA 4.0; beat annotations from "
    "ASAP (Foscarin et al., ISMIR 2020), CC BY-NC-SA 4.0."
)
PIANO_DATA_DIR = Path(__file__).resolve().parent.parent / "benchmark_data" / "piano"
METRIC_KEYS = (
    "note_precision",
    "note_recall",
    "note_f1",
    "onset_error_ms_mean",
    "onset_error_ms_median",
    "offset_error_ms_mean",
    "offset_error_ms_median",
    "beat_f1",
    "beat_precision",
    "beat_recall",
)

PIANO_REQUIRED_CATEGORIES: dict[str, str] = {
    "single_melody": "单音旋律",
    "block_chords": "多音和弦",
    "arpeggios": "分解和弦",
    "dense_polyphony": "密集复调",
    "soft_notes": "弱音",
    "fast_ornaments": "快速装饰音",
    "sustain_pedal": "延音踏板",
    "long_overlap": "长音与相邻音重叠",
    "dynamics": "强弱变化",
    "irregular_rhythm": "不规则节奏",
}


@dataclass
class PianoCase:
    name: str
    category: str
    title: str
    description: str
    audio: np.ndarray
    sample_rate: int
    notes: list[NoteEvent]
    beat_times: np.ndarray
    duration_s: float
    pedal_events: list[tuple[float, int]] = field(default_factory=list)
    config_overrides: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def reference_notes(self) -> list[NoteEvent]:
        return [note.copy_with() for note in self.notes]

    def write_wav(self, path: str | Path) -> str:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(target), self.audio, int(self.sample_rate), subtype="FLOAT")
        return str(target)


@dataclass
class RealPianoFixture:
    name: str
    title: str
    composer: str
    maestro_split: str
    audio_path: str
    midi_path: str
    notes: list[NoteEvent]
    beat_times: np.ndarray
    downbeat_times: np.ndarray
    pedal_events: list[dict[str, Any]]
    duration_s: float
    license: str = PIANO_LICENSE_REAL
    attribution: str = PIANO_ATTRIBUTION_REAL
    metadata: dict[str, Any] = field(default_factory=dict)

    def reference_notes(self) -> list[NoteEvent]:
        return [note.copy_with() for note in self.notes]

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "composer": self.composer,
            "maestro_split": self.maestro_split,
            "audio_path": self.audio_path,
            "midi_path": self.midi_path,
            "note_count": len(self.notes),
            "beat_count": len(self.beat_times),
            "pedal_event_count": len(self.pedal_events),
            "duration_s": round(self.duration_s, 6),
            "license": self.license,
            "attribution": self.attribution,
            "metadata": self.metadata,
        }


def _note(
    pitch: int,
    start: float,
    end: float,
    *,
    velocity: int = 84,
    voice: int = 0,
    flags: tuple[str, ...] = (),
) -> NoteEvent:
    return NoteEvent(
        pitch=int(pitch),
        start=float(start),
        end=float(end),
        velocity=int(velocity),
        voice=int(voice),
        confidence=1.0,
        source="piano_synthetic_truth",
        flags=flags,
    )


def _beats(start: float, bpm: float, end_time: float) -> np.ndarray:
    period = 60.0 / float(bpm)
    count = int(np.floor((end_time - start) / period + 1e-9)) + 1
    return start + np.arange(max(0, count), dtype=np.float64) * period


def _pedal_down_intervals(
    pedal_events: Sequence[tuple[float, int]],
) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    down_at: float | None = None
    ordered = sorted(
        enumerate(pedal_events), key=lambda item: (float(item[1][0]), item[0])
    )
    for _index, (time_s, value) in ordered:
        if int(value) >= 64 and down_at is None:
            down_at = float(time_s)
        elif int(value) < 64 and down_at is not None:
            if float(time_s) > down_at:
                intervals.append((down_at, float(time_s)))
            down_at = None
    return intervals


def _sounding_notes_with_pedal(
    notes: Sequence[NoteEvent], pedal_events: Sequence[tuple[float, int]]
) -> list[NoteEvent]:
    intervals = _pedal_down_intervals(pedal_events)
    sounding: list[NoteEvent] = []
    for note in notes:
        end = float(note.end)
        for down_at, up_at in intervals:
            if down_at <= end < up_at:
                end = up_at
                break
        sounding.append(note if end == note.end else note.copy_with(end=end))
    return sounding


def _render_case_audio(
    notes: Sequence[NoteEvent],
    duration_s: float,
    *,
    pedal_events: Sequence[tuple[float, int]] = (),
    seed: int = 0,
) -> np.ndarray:
    sounding = (
        _sounding_notes_with_pedal(notes, pedal_events) if pedal_events else list(notes)
    )
    return render_notes(
        sounding,
        float(duration_s),
        sample_rate=DEFAULT_SR,
        default_instrument="piano",
        seed=int(seed),
    )


def _single_melody() -> PianoCase:
    bpm, start = 100.0, 0.2
    period = 60.0 / bpm
    pitches = [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 64]
    notes = [
        _note(
            pitch,
            start + index * period,
            start + index * period + period * 0.90,
            velocity=78 + (index % 4) * 4,
        )
        for index, pitch in enumerate(pitches)
    ]
    end_time = max(note.end for note in notes) + 0.28
    return PianoCase(
        name="single_melody",
        category="monophonic_melody",
        title=PIANO_REQUIRED_CATEGORIES["single_melody"],
        description="100 BPM，相邻音级进的 12 音单声部钢琴旋律。",
        audio=_render_case_audio(notes, end_time, seed=101),
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=_beats(start, bpm, end_time),
        duration_s=end_time,
        metadata={"ground_truth": "synthetic_additive_piano", "expected_voice_count": 1},
    )


def _block_chords() -> PianoCase:
    bpm, start = 96.0, 0.2
    period = 60.0 / bpm
    progression = [
        [60, 64, 67],
        [57, 60, 64],
        [53, 57, 60, 65],
        [55, 59, 62, 67],
        [62, 65, 69],
        [60, 64, 67, 72],
        [57, 60, 64, 69],
        [48, 55, 60, 64, 67],
    ]
    notes: list[NoteEvent] = []
    for chord_index, chord in enumerate(progression):
        chord_start = start + chord_index * 2.0 * period
        for pitch in chord:
            notes.append(
                _note(
                    pitch,
                    chord_start,
                    chord_start + 2.0 * period * 0.86,
                    velocity=76 + (chord_index % 4) * 4 + (2 if pitch >= 67 else 0),
                )
            )
    end_time = max(note.end for note in notes) + 0.30
    return PianoCase(
        name="block_chords",
        category="block_chords",
        title=PIANO_REQUIRED_CATEGORIES["block_chords"],
        description="96 BPM，每两拍一次三至五音同时起音的和弦进行，含转位与七和弦。",
        audio=_render_case_audio(notes, end_time, seed=102),
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=_beats(start, bpm, end_time),
        duration_s=end_time,
        metadata={"ground_truth": "synthetic_additive_piano", "expected_voice_count": 5},
    )


def _arpeggios() -> PianoCase:
    bpm, start = 112.0, 0.2
    period = 60.0 / bpm
    step = period / 2.0
    patterns = [
        [48, 55, 60, 64, 67, 72, 67, 64],
        [45, 52, 57, 60, 64, 69, 64, 60],
        [41, 48, 53, 57, 60, 65, 60, 57],
        [43, 50, 55, 59, 62, 67, 62, 59],
    ]
    notes: list[NoteEvent] = []
    serial = 0
    for pattern in patterns:
        for pitch in pattern:
            notes.append(
                _note(
                    pitch,
                    start + serial * step,
                    start + serial * step + step * 0.88,
                    velocity=88 if serial % 4 == 0 else 72,
                )
            )
            serial += 1
    end_time = max(note.end for note in notes) + 0.28
    return PianoCase(
        name="arpeggios",
        category="arpeggios",
        title=PIANO_REQUIRED_CATEGORIES["arpeggios"],
        description="112 BPM，C/Am/F/G 四个分解和弦的八分音符上下行琶音，共 32 音。",
        audio=_render_case_audio(notes, end_time, seed=103),
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=_beats(start, bpm, end_time),
        duration_s=end_time,
        metadata={"ground_truth": "synthetic_additive_piano", "expected_voice_count": 1},
    )


def _dense_polyphony() -> PianoCase:
    bpm, start = 120.0, 0.2
    period = 60.0 / bpm
    notes: list[NoteEvent] = []
    soprano = [
        72, 74, 76, 77, 79, 81, 83, 84, 86, 84, 83, 81,
        79, 77, 76, 74, 72, 74, 76, 79, 81, 84, 83, 79,
    ]
    for index, pitch in enumerate(soprano):
        note_start = start + index * period / 2.0
        notes.append(
            _note(pitch, note_start, note_start + 0.22, velocity=88, voice=0)
        )
    alto = [64, 65, 64, 67, 65, 64, 62, 64, 65, 67, 69, 67]
    tenor = [55, 57, 59, 60, 59, 57, 55, 57, 59, 60, 62, 60]
    for index, pitch in enumerate(alto):
        note_start = start + index * period
        notes.append(
            _note(pitch, note_start, note_start + 0.62, velocity=76, voice=1)
        )
    for index, pitch in enumerate(tenor):
        note_start = start + index * period + period / 2.0
        notes.append(
            _note(pitch, note_start, note_start + 0.58, velocity=72, voice=2)
        )
    for index, pitch in enumerate([36, 41, 43, 45, 41, 36]):
        note_start = start + index * 1.0
        notes.append(
            _note(pitch, note_start, note_start + 1.12, velocity=86, voice=3)
        )
    end_time = max(note.end for note in notes) + 0.30
    return PianoCase(
        name="dense_polyphony",
        category="dense_polyphony",
        title=PIANO_REQUIRED_CATEGORIES["dense_polyphony"],
        description="120 BPM，四声部密集复调：十六分高声部、两个切分/延留内声部与八度低音长音，共 54 音。",
        audio=_render_case_audio(notes, end_time, seed=104),
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=_beats(start, bpm, end_time),
        duration_s=end_time,
        metadata={"ground_truth": "synthetic_additive_piano", "expected_voice_count": 4},
    )


def _soft_notes() -> PianoCase:
    bpm, start = 90.0, 0.2
    period = 60.0 / bpm
    pitches = [64, 67, 69, 71, 72, 71, 69, 67, 64, 62, 60, 64]
    velocities = [94, 34, 90, 32, 94, 36, 90, 34, 92, 32, 88, 36]
    notes = [
        _note(
            pitch,
            start + index * period,
            start + index * period + period * 0.88,
            velocity=velocity,
        )
        for index, (pitch, velocity) in enumerate(zip(pitches, velocities))
    ]
    end_time = max(note.end for note in notes) + 0.28
    return PianoCase(
        name="soft_notes",
        category="soft_notes",
        title=PIANO_REQUIRED_CATEGORIES["soft_notes"],
        description="90 BPM，正常力度旋律中交替穿插 velocity 32–36 的弱音（约 −10 dB 相对幅度），共 6 个弱音。",
        audio=_render_case_audio(notes, end_time, seed=105),
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=_beats(start, bpm, end_time),
        duration_s=end_time,
        metadata={
            "ground_truth": "synthetic_additive_piano",
            "soft_velocity_max": 40,
            "soft_note_count": sum(1 for value in velocities if value <= 40),
        },
    )


def _fast_ornaments() -> PianoCase:
    bpm, start = 104.0, 0.2
    ornament = ("ornament",)
    notes: list[NoteEvent] = [
        _note(72, 0.20, 0.62, velocity=90),
        _note(74, 0.66, 1.08, velocity=88),
        _note(77, 1.10, 1.16, velocity=78, flags=ornament),
        _note(79, 1.17, 1.72, velocity=92),
        _note(81, 2.20, 2.265, velocity=88, flags=ornament),
        _note(79, 2.27, 2.335, velocity=80, flags=ornament),
        _note(77, 2.34, 2.405, velocity=80, flags=ornament),
        _note(79, 2.41, 2.70, velocity=90),
    ]
    trill_pitches = [84, 86, 84, 86, 84, 86, 84, 86, 84]
    trill_start = 3.20
    for index, pitch in enumerate(trill_pitches):
        note_start = trill_start + index * 0.07
        duration = 0.065 if index < len(trill_pitches) - 1 else 0.26
        notes.append(
            _note(
                pitch,
                note_start,
                note_start + duration,
                velocity=84 if index % 2 == 0 else 80,
                flags=ornament if duration <= 0.08 else (),
            )
        )
    notes.extend(
        [
            _note(79, 4.40, 4.70, velocity=88),
            _note(76, 4.72, 4.785, velocity=78, flags=ornament),
            _note(74, 4.79, 4.855, velocity=78, flags=ornament),
            _note(72, 4.86, 5.40, velocity=88),
            _note(67, 5.45, 6.05, velocity=86),
        ]
    )
    notes.sort(key=lambda item: (item.start, item.pitch))
    end_time = max(note.end for note in notes) + 0.28
    ornament_count = sum(1 for note in notes if "ornament" in note.flags)
    return PianoCase(
        name="fast_ornaments",
        category="fast_ornaments",
        title=PIANO_REQUIRED_CATEGORIES["fast_ornaments"],
        description=(
            "104 BPM，装饰音测试：60–65 ms 倚音/回音/短颤音"
            f"（{ornament_count} 个装饰音）与正常旋律音混合；默认最短音符仍为 50 ms。"
        ),
        audio=_render_case_audio(notes, end_time, seed=106),
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=_beats(start, bpm, end_time),
        duration_s=end_time,
        metadata={
            "ground_truth": "synthetic_additive_piano",
            "ornament_note_count": ornament_count,
            "ornament_durations_ms": sorted(
                round(note.duration * 1000.0, 1)
                for note in notes
                if "ornament" in note.flags
            ),
        },
    )


def _sustain_pedal() -> PianoCase:
    bpm, start = 84.0, 0.2
    period = 60.0 / bpm
    chords = [
        (48, [60, 64, 67]),
        (45, [57, 60, 64]),
        (41, [53, 57, 60]),
        (43, [55, 59, 62]),
        (48, [60, 64, 67]),
        (45, [57, 60, 64]),
        (38, [50, 53, 57]),
        (43, [55, 59, 62]),
    ]
    notes: list[NoteEvent] = []
    for index, (bass, chord) in enumerate(chords):
        chord_start = start + index * period
        key_release = chord_start + 0.22
        notes.append(_note(bass, chord_start, key_release, velocity=88, voice=1))
        for pitch in chord:
            notes.append(
                _note(pitch, chord_start, key_release, velocity=80 + (index % 3) * 2, voice=0)
            )
    pedal_events: list[tuple[float, int]] = []
    for group in range(4):
        group_start = start + group * 2.0 * period
        group_end = start + (group * 2 + 2) * period
        down_at = group_start - 0.02
        up_at = group_end - 0.05
        pedal_events.extend([(round(down_at, 6), 127), (round(up_at, 6), 0)])
    sounding_end = max(
        note.end for note in _sounding_notes_with_pedal(notes, pedal_events)
    )
    end_time = sounding_end + 0.42
    return PianoCase(
        name="sustain_pedal",
        category="sustain_pedal",
        title=PIANO_REQUIRED_CATEGORIES["sustain_pedal"],
        description="84 BPM，每两拍一组的四组延音踏板（CC64 下/上共 8 个事件）；琴键 0.22 s 后松开但声音持续到抬踏板，标注保留标准 MIDI 键释放时长。",
        audio=_render_case_audio(notes, end_time, pedal_events=pedal_events, seed=107),
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=_beats(start, bpm, end_time),
        duration_s=end_time,
        pedal_events=pedal_events,
        metadata={
            "ground_truth": "synthetic_additive_piano",
            "pedal_model": "notes sounding while CC64>=64 extend acoustically to pedal-up; labels are key durations",
            "key_duration_s": 0.22,
        },
    )


def _long_overlap() -> PianoCase:
    bpm, start = 96.0, 0.2
    period = 60.0 / bpm
    step = period / 2.0
    notes: list[NoteEvent] = [
        _note(48, start, 5.00, velocity=84, voice=1),
        _note(55, start, 4.90, velocity=76, voice=2),
        _note(62, 0.75, 4.00, velocity=74, voice=3),
    ]
    melody = [72, 74, 76, 79, 76, 74, 72, 74, 76, 77, 79, 76]
    for index, pitch in enumerate(melody):
        note_start = start + index * step
        # Adjacent legato melody notes overlap the following note by ~0.10 s.
        notes.append(
            _note(pitch, note_start, note_start + step + 0.10, velocity=84 + (index % 3) * 3, voice=0)
        )
    end_time = max(note.end for note in notes) + 0.30
    return PianoCase(
        name="long_overlap",
        category="long_overlap",
        title=PIANO_REQUIRED_CATEGORIES["long_overlap"],
        description="96 BPM，低音 C3/G3 长音与内声部长音持续跨越整段十六分/八分连奏旋律；旋律相邻音彼此重叠约 0.10 s。",
        audio=_render_case_audio(notes, end_time, seed=108),
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=_beats(start, bpm, end_time),
        duration_s=end_time,
        metadata={"ground_truth": "synthetic_additive_piano", "expected_voice_count": 4},
    )


def _dynamics() -> PianoCase:
    bpm, start = 100.0, 0.2
    period = 60.0 / bpm
    pitches = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 74, 69, 62]
    velocities = [26, 36, 48, 62, 78, 94, 110, 118, 108, 94, 78, 62, 46, 32]
    notes = [
        _note(
            pitch,
            start + index * period,
            start + index * period + period * 0.85,
            velocity=velocity,
        )
        for index, (pitch, velocity) in enumerate(zip(pitches, velocities))
    ]
    end_time = max(note.end for note in notes) + 0.28
    return PianoCase(
        name="dynamics",
        category="dynamics",
        title=PIANO_REQUIRED_CATEGORIES["dynamics"],
        description="100 BPM，14 音上行再回落的力度曲线：velocity 26 → 118 → 32，覆盖 pp 至 ff。",
        audio=_render_case_audio(notes, end_time, seed=109),
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=_beats(start, bpm, end_time),
        duration_s=end_time,
        metadata={
            "ground_truth": "synthetic_additive_piano",
            "velocity_min": min(velocities),
            "velocity_max": max(velocities),
        },
    )


def _irregular_rhythm() -> PianoCase:
    start = 0.2
    intervals = [
        0.37, 0.46, 0.39, 0.55, 0.48, 0.36, 0.61, 0.44,
        0.52, 0.41, 0.58, 0.47, 0.35, 0.53, 0.42,
    ]
    beat_list = [start]
    for interval in intervals:
        beat_list.append(beat_list[-1] + interval)
    beat_times = np.asarray(beat_list, dtype=np.float64)
    pitches = [72, 74, 76, 77, 79, 81, 79, 77, 76, 74, 72, 74, 76, 79, 76]
    notes: list[NoteEvent] = []
    for index, pitch in enumerate(pitches):
        note_start = float(beat_times[index])
        interval = float(beat_times[index + 1] - beat_times[index])
        note_end = note_start + max(0.16, interval * 0.80)
        notes.append(_note(pitch, note_start, note_end, velocity=82 + (index % 4) * 3, voice=0))
    inner_pitches = [60, 62, 64, 65, 67, 65, 64, 62]
    for index, pitch in enumerate(inner_pitches):
        beat = float(beat_times[index])
        interval = float(beat_times[index + 1] - beat_times[index])
        note_start = beat + interval * 0.37
        notes.append(
            _note(
                pitch,
                note_start,
                note_start + max(0.12, interval * 0.32),
                velocity=66,
                voice=1,
            )
        )
    notes.sort(key=lambda item: (item.start, item.pitch))
    end_time = max(note.end for note in notes) + 0.30
    return PianoCase(
        name="irregular_rhythm",
        category="irregular_rhythm",
        title=PIANO_REQUIRED_CATEGORIES["irregular_rhythm"],
        description="不规则起音间隔 0.35–0.61 s（非等距拍点/自由速度感）的旋律，加 8 个非整数比例（0.37）切分内声部；节拍参考为构造的 16 个拍点。",
        audio=_render_case_audio(notes, end_time, seed=110),
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=beat_times,
        duration_s=end_time,
        metadata={
            "ground_truth": "synthetic_additive_piano",
            "beat_interval_min_s": float(np.min(np.diff(beat_times))),
            "beat_interval_max_s": float(np.max(np.diff(beat_times))),
        },
    )


BUILDERS = {
    "single_melody": _single_melody,
    "block_chords": _block_chords,
    "arpeggios": _arpeggios,
    "dense_polyphony": _dense_polyphony,
    "soft_notes": _soft_notes,
    "fast_ornaments": _fast_ornaments,
    "sustain_pedal": _sustain_pedal,
    "long_overlap": _long_overlap,
    "dynamics": _dynamics,
    "irregular_rhythm": _irregular_rhythm,
}


def build_piano_case(name: str) -> PianoCase:
    if name not in BUILDERS:
        raise KeyError(f"unknown piano synthetic case: {name!r}")
    return BUILDERS[name]()


def build_piano_suite(names: Iterable[str] | None = None) -> list[PianoCase]:
    selected = list(names) if names is not None else list(BUILDERS)
    unknown = [name for name in selected if name not in BUILDERS]
    if unknown:
        raise ValueError(
            f"Unknown piano synthetic case(s): {unknown}; available: {list(BUILDERS)}"
        )
    return [build_piano_case(name) for name in selected]


def write_ground_truth_midi(case: PianoCase, path: str | Path) -> str:
    """Write a standard type-1 MIDI annotation (notes + CC64 pedal events).

    A fixed 120 BPM / 480 PPQ time base is used so tick positions reproduce
    the exact generated seconds; this is an annotation file, not a claim about
    the musical tempo of the case (beat references live beside the case).
    """

    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    ticks_per_beat = 480
    tempo_us = 500_000
    ticks_per_second = ticks_per_beat * 1_000_000.0 / tempo_us

    def ticks(seconds: float) -> int:
        return int(round(max(0.0, float(seconds)) * ticks_per_second))

    midi = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
    conductor = mido.MidiTrack()
    conductor.append(mido.MetaMessage("track_name", name="Piano Ground Truth Tempo", time=0))
    conductor.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    conductor.append(
        mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0)
    )
    midi.tracks.append(conductor)

    events: list[tuple[int, int, int, mido.Message]] = []
    serial = 0
    for time_s, value in sorted(case.pedal_events, key=lambda item: (item[0], item[1])):
        events.append(
            (
                ticks(time_s),
                0,
                serial,
                mido.Message("control_change", channel=0, control=64, value=int(value), time=0),
            )
        )
        serial += 1
    for note in sorted(case.notes, key=lambda item: (item.start, item.pitch, item.end)):
        on_tick = ticks(note.start)
        off_tick = max(on_tick + 1, ticks(note.end))
        events.append(
            (
                on_tick,
                2,
                serial,
                mido.Message(
                    "note_on",
                    channel=0,
                    note=int(note.pitch),
                    velocity=int(np.clip(note.velocity, 1, 127)),
                    time=0,
                ),
            )
        )
        serial += 1
        events.append(
            (
                off_tick,
                1,
                serial,
                mido.Message("note_off", channel=0, note=int(note.pitch), velocity=0, time=0),
            )
        )
        serial += 1
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name="Piano Ground Truth", time=0))
    track.append(mido.Message("program_change", channel=0, program=0, time=0))
    last_tick = 0
    for absolute_tick, _priority, _serial, message in sorted(events, key=lambda item: (item[0], item[1], item[2])):
        tick = max(last_tick, int(absolute_tick))
        track.append(message.copy(time=tick - last_tick))
        last_tick = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    midi.tracks.append(track)
    midi.save(str(target))
    return str(target)


def write_ground_truth_midi_with_labels(case: PianoCase, directory: str | Path) -> dict[str, str]:
    out = Path(directory).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    midi_path = write_ground_truth_midi(case, out / f"{case.name}.mid")
    payload = {
        "case": case.name,
        "category": case.category,
        "title": case.title,
        "description": case.description,
        "synthetic_ground_truth": True,
        "ground_truth_source": "deterministic additive piano synthesis with exact generated labels",
        "duration_s": case.duration_s,
        "sample_rate": case.sample_rate,
        "beat_times": [round(float(value), 6) for value in case.beat_times],
        "pedal_events": [[round(float(t), 6), int(v)] for t, v in case.pedal_events],
        "notes": [
            {
                "pitch": note.pitch,
                "start": round(note.start, 6),
                "end": round(note.end, 6),
                "duration": round(note.duration, 6),
                "velocity": note.velocity,
                "voice": note.voice,
                "flags": list(note.flags),
            }
            for note in case.notes
        ],
        "metadata": case.metadata,
    }
    write_json(out / f"{case.name}.json", payload)
    return {"midi": midi_path, "labels": str(out / f"{case.name}.json")}


def _manifest(root: str | Path | None = None) -> dict[str, Any]:
    base = Path(root).expanduser().resolve() if root is not None else PIANO_DATA_DIR / "real"
    manifest_path = base / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"missing real piano fixture manifest: {manifest_path}; see benchmark_data/piano/real/README.md"
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def available_real_piano_fixtures(root: str | Path | None = None) -> list[str]:
    base = Path(root).expanduser().resolve() if root is not None else PIANO_DATA_DIR / "real"
    try:
        manifest = _manifest(root)
    except FileNotFoundError:
        return []
    return [
        row["name"]
        for row in manifest.get("fixtures", [])
        if row.get("audio_file")
        and row.get("midi_file")
        and (base / row["audio_file"]).is_file()
        and (base / row["midi_file"]).is_file()
    ]


def load_real_piano_fixture(
    name: str, root: str | Path | None = None
) -> RealPianoFixture:
    base = Path(root).expanduser().resolve() if root is not None else PIANO_DATA_DIR / "real"
    manifest = _manifest(root)
    rows = {row["name"]: row for row in manifest.get("fixtures", [])}
    if name not in rows:
        raise KeyError(
            f"unknown real piano fixture: {name!r}; available: {sorted(rows)}"
        )
    row = rows[name]
    audio_path = base / row["audio_file"]
    midi_path = base / row["midi_file"]
    if not audio_path.is_file() or not midi_path.is_file():
        raise FileNotFoundError(
            f"missing real piano fixture files: {audio_path} / {midi_path}"
        )
    expected_audio_sha = row.get("audio_sha256")
    expected_midi_sha = row.get("midi_sha256")
    if not expected_audio_sha or not expected_midi_sha:
        raise ValueError(
            f"real piano fixture {name!r} has no audio/midi SHA256 in the manifest"
        )
    actual_audio_sha = _sha256_path(audio_path)
    actual_midi_sha = _sha256_path(midi_path)
    if actual_audio_sha != expected_audio_sha:
        raise ValueError(
            f"real piano fixture {name!r} audio SHA256 mismatch: "
            f"expected {expected_audio_sha}, got {actual_audio_sha}"
        )
    if actual_midi_sha != expected_midi_sha:
        raise ValueError(
            f"real piano fixture {name!r} MIDI SHA256 mismatch: "
            f"expected {expected_midi_sha}, got {actual_midi_sha}"
        )
    expected_audio_bytes = row.get("audio_bytes")
    expected_midi_bytes = row.get("midi_bytes")
    if expected_audio_bytes is not None and audio_path.stat().st_size != int(
        expected_audio_bytes
    ):
        raise ValueError(
            f"real piano fixture {name!r} audio byte count does not match the manifest"
        )
    if expected_midi_bytes is not None and midi_path.stat().st_size != int(
        expected_midi_bytes
    ):
        raise ValueError(
            f"real piano fixture {name!r} MIDI byte count does not match the manifest"
        )
    midi = read_midi_file(midi_path, source=name)
    info = sf.info(str(audio_path))
    metadata = {
        "maestro_split": row.get("maestro_split"),
        "original_audio_member": row.get("original_audio_member"),
        "original_audio_sha256": row.get("original_audio_sha256"),
        "audio_sha256": row.get("audio_sha256"),
        "midi_sha256": row.get("midi_sha256"),
        "audio_sha256_verified": True,
        "midi_sha256_verified": True,
        "asap_midi_performance": row.get("asap_midi_performance"),
        "asap_annotation_tsv": row.get("asap_annotation_tsv"),
        "asap_annotation_tsv_sha256": row.get("asap_annotation_tsv_sha256"),
        "conversion": "MAESTRO original stereo PCM16 WAV downmixed to mono and resampled to 22050 Hz PCM16; no time shift or trim",
        "midi_track_count": midi.track_count,
        "midi_ticks_per_beat": midi.ticks_per_beat,
        "midi_unresolved_note_ons": midi.unresolved_note_ons,
        "time_signatures": row.get("time_signatures"),
    }
    return RealPianoFixture(
        name=name,
        title=str(row.get("title", name)),
        composer=str(row.get("composer", "")),
        maestro_split=str(row.get("maestro_split", "")),
        audio_path=str(audio_path),
        midi_path=str(midi_path),
        notes=midi.notes,
        beat_times=np.asarray(row.get("beat_times", []), dtype=np.float64),
        downbeat_times=np.asarray(row.get("downbeat_times", []), dtype=np.float64),
        pedal_events=list(midi.pedal_events),
        duration_s=float(info.frames) / float(info.samplerate),
        metadata=metadata,
    )


def reference_descriptors(
    notes: Sequence[NoteEvent],
    beat_times: Sequence[float] | np.ndarray,
    pedal_events: Sequence[Any] | None = None,
) -> dict[str, Any]:
    note_list = list(notes)
    durations = np.asarray([note.duration for note in note_list], dtype=np.float64)
    velocities = [int(note.velocity) for note in note_list]
    starts = sorted(float(note.start) for note in note_list)
    distinct_starts = (
        np.unique(np.round(np.asarray(starts, dtype=np.float64), 6))
        if starts
        else np.array([], dtype=np.float64)
    )
    events: list[tuple[float, int]] = []
    for note in note_list:
        events.append((float(note.start), 1))
        events.append((float(note.end), -1))
    events.sort(key=lambda item: (item[0], item[1]))
    active = max_polyphony = 0
    for _time, delta in events:
        active += delta
        max_polyphony = max(max_polyphony, active)
    beats = np.asarray(list(beat_times), dtype=np.float64)
    beat_intervals = np.diff(beats) if len(beats) > 1 else np.array([], dtype=np.float64)
    simultaneous_groups = len(_chord_clusters(note_list))
    pedal_count = len(list(pedal_events or []))
    return {
        "note_count": len(note_list),
        "pitch_min": min((n.pitch for n in note_list), default=None),
        "pitch_max": max((n.pitch for n in note_list), default=None),
        "velocity_min": min(velocities, default=None),
        "velocity_max": max(velocities, default=None),
        "dynamic_range_velocity": (
            max(velocities) - min(velocities) if velocities else None
        ),
        "soft_note_count_velocity_le_40": sum(1 for v in velocities if v <= 40),
        "duration_ms_min": round(float(np.min(durations)) * 1000.0, 2) if len(durations) else None,
        "duration_ms_median": round(float(np.median(durations)) * 1000.0, 2) if len(durations) else None,
        "duration_ms_max": round(float(np.max(durations)) * 1000.0, 2) if len(durations) else None,
        "max_polyphony": int(max_polyphony),
        "fast_onset_interval_count_le_80ms": int(
            np.count_nonzero(
                (np.diff(distinct_starts) > 1e-9)
                & (np.diff(distinct_starts) <= 0.08 + 1e-9)
            )
        ) if len(distinct_starts) > 1 else 0,
        "distinct_onset_count": int(len(distinct_starts)),
        "simultaneous_onset_groups_ge3": simultaneous_groups,
        "pedal_event_count": pedal_count,
        "beat_count": int(len(beats)),
        "beat_interval_min_s": round(float(np.min(beat_intervals)), 4) if len(beat_intervals) else None,
        "beat_interval_median_s": round(float(np.median(beat_intervals)), 4) if len(beat_intervals) else None,
        "beat_interval_max_s": round(float(np.max(beat_intervals)), 4) if len(beat_intervals) else None,
        "beat_interval_cv": (
            round(float(np.std(beat_intervals) / np.mean(beat_intervals)), 4)
            if len(beat_intervals) and float(np.mean(beat_intervals)) > 0
            else None
        ),
    }


def _core_signature(note: NoteEvent) -> tuple[Any, ...]:
    return (
        int(note.pitch),
        float(note.start),
        float(note.end),
        int(note.velocity),
        int(note.voice),
    )


def _removed_raw_indices(
    raw_notes: Sequence[NoteEvent], kept_notes: Sequence[NoteEvent]
) -> list[int]:
    """Return indices of raw notes not present (by core values) in ``kept_notes``."""

    remaining: dict[tuple[Any, ...], int] = {}
    for note in kept_notes:
        key = _core_signature(note)
        remaining[key] = remaining.get(key, 0) + 1
    removed: list[int] = []
    for index, note in enumerate(raw_notes):
        key = _core_signature(note)
        if remaining.get(key, 0) > 0:
            remaining[key] -= 1
        else:
            removed.append(index)
    return removed


def _survivors_match_raw_exactly(
    raw_notes: Sequence[NoteEvent], kept_notes: Sequence[NoteEvent]
) -> tuple[bool, int]:
    """Check kept notes are an order-preserving subset with identical core values."""

    raw_iter = iter(enumerate(raw_notes))
    changed = 0
    matched = 0
    for kept in kept_notes:
        key = _core_signature(kept)
        for index, raw_note in raw_iter:
            if _core_signature(raw_note) == key:
                matched += 1
                if kept.pitch != raw_note.pitch or kept.start != raw_note.start or kept.end != raw_note.end or kept.velocity != raw_note.velocity or kept.voice != raw_note.voice:
                    changed += 1
                break
        else:
            return False, changed + 1
    return changed == 0, changed


def _chord_clusters(reference: Sequence[NoteEvent]) -> list[list[int]]:
    ordered = sorted(range(len(reference)), key=lambda i: (reference[i].start, reference[i].pitch))
    clusters: list[list[int]] = []
    current: list[int] = []
    anchor: float | None = None
    for index in ordered:
        start = float(reference[index].start)
        if anchor is None or start - anchor <= 0.035:
            current.append(index)
            anchor = start if anchor is None else anchor
        else:
            if len(current) >= 3:
                clusters.append(current)
            current = [index]
            anchor = start
    if len(current) >= 3:
        clusters.append(current)
    return clusters


def _safety_analysis(
    reference: Sequence[NoteEvent],
    raw_notes: Sequence[NoteEvent],
    variants: dict[str, dict[str, Any]],
    raw_metrics: dict[str, Any],
    metrics_by_mode: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    pairs = _matched_pairs(reference, raw_notes, onset_tolerance_s=0.05)
    raw_to_ref = {int(raw_index): int(ref_index) for ref_index, raw_index in pairs}
    matched_ref = set(raw_to_ref.values())
    matched_raw = set(raw_to_ref)
    raw_voices = sorted({int(note.voice) for note in raw_notes})
    reference_voice_count = len({int(note.voice) for note in reference})
    chords = _chord_clusters(reference)
    soft_reference = {
        index for index, note in enumerate(reference) if int(note.velocity) <= 40
    }
    ornament_reference = {
        index
        for index, note in enumerate(reference)
        if "ornament" in note.flags
    }

    per_mode: dict[str, Any] = {}
    for mode in ("light", "medium"):
        kept = variants[mode]["notes"]
        report = variants[mode]["report"]
        removed_indices = _removed_raw_indices(raw_notes, kept)
        if len(removed_indices) != len(report.filtered_notes):
            # fall back to signature-less mapping: still count true removals
            removed_indices_valid = False
        else:
            removed_indices_valid = True
        removed_set = set(removed_indices)
        removed_true = [j for j in removed_indices if j in matched_raw]
        removed_extra = [j for j in removed_indices if j not in matched_raw]
        exact_subset, changed = _survivors_match_raw_exactly(raw_notes, kept)
        voice_counts_after = {
            str(voice): sum(1 for note in kept if int(note.voice) == voice)
            for voice in sorted({int(note.voice) for note in kept})
        }
        voices_lost = [
            int(voice) for voice in raw_voices if int(voice) not in {int(n.voice) for n in kept}
        ]
        chord_groups_raw_full = 0
        chord_groups_retained_full = 0
        for cluster in chords:
            # Use one-to-one matched raw note per reference index when present.
            matched_for_cluster = [
                j for j, ref_index in raw_to_ref.items() if ref_index in cluster
            ]
            if len(matched_for_cluster) == len(cluster):
                chord_groups_raw_full += 1
                if all(j not in removed_set for j in matched_for_cluster):
                    chord_groups_retained_full += 1

        removed_true_details: list[dict[str, Any]] = []
        for position, raw_index in enumerate(removed_indices):
            if raw_index not in matched_raw:
                continue
            raw_note = raw_notes[raw_index]
            ref_index = raw_to_ref[raw_index]
            ref_note = reference[ref_index]
            entry = (
                dict(report.filtered_notes[position])
                if removed_indices_valid and position < len(report.filtered_notes)
                else {}
            )
            removed_true_details.append(
                {
                    "pitch": raw_note.pitch,
                    "pitch_name": pitch_to_name(raw_note.pitch),
                    "raw_start_s": round(raw_note.start, 6),
                    "raw_end_s": round(raw_note.end, 6),
                    "reference_start_s": round(ref_note.start, 6),
                    "reference_end_s": round(ref_note.end, 6),
                    "velocity": raw_note.velocity,
                    "voice": raw_note.voice,
                    "codes": list(entry.get("codes", [])),
                    "reason": entry.get("reason", ""),
                }
            )
        per_mode[mode] = {
            "removed_count": len(removed_indices),
            "removed_raw_notes_matched_to_reference": len(removed_true),
            "removed_extra_or_unmatched": len(removed_extra),
            "removed_true_details": removed_true_details,
            "removed_extra_details": [
                {
                    "pitch": raw_notes[j].pitch,
                    "start_s": round(raw_notes[j].start, 6),
                    "end_s": round(raw_notes[j].end, 6),
                    "voice": raw_notes[j].voice,
                }
                for j in removed_extra
            ],
            "removed_indices_match_report": bool(removed_indices_valid),
            "recall_delta_vs_off": round(
                float(metrics_by_mode[mode]["note_recall"])
                - float(raw_metrics["note_recall"]),
                6,
            ),
            "precision_delta_vs_off": round(
                float(metrics_by_mode[mode]["note_precision"])
                - float(raw_metrics["note_precision"]),
                6,
            ),
            "f1_delta_vs_off": round(
                float(metrics_by_mode[mode]["note_f1"])
                - float(raw_metrics["note_f1"]),
                6,
            ),
            "beat_f1_delta_vs_off": round(
                float(metrics_by_mode[mode].get("beat_f1") or 0.0)
                - float(raw_metrics.get("beat_f1") or 0.0),
                6,
            ),
            "onset_error_ms_mean_delta": round(
                float(metrics_by_mode[mode].get("onset_error_ms_mean") or 0.0)
                - float(raw_metrics.get("onset_error_ms_mean") or 0.0),
                4,
            ),
            "offset_error_ms_mean_delta": round(
                float(metrics_by_mode[mode].get("offset_error_ms_mean") or 0.0)
                - float(raw_metrics.get("offset_error_ms_mean") or 0.0),
                4,
            ),
            "soft_reference_note_total": len(soft_reference),
            "soft_reference_detected_raw": len(soft_reference & matched_ref),
            "soft_reference_removed_true": sum(
                1 for raw_index in removed_true if raw_to_ref[raw_index] in soft_reference
            ),
            "ornament_reference_note_total": len(ornament_reference),
            "ornament_reference_detected_raw": len(ornament_reference & matched_ref),
            "ornament_reference_removed_true": sum(
                1 for raw_index in removed_true if raw_to_ref[raw_index] in ornament_reference
            ),
            "chord_groups_reference_ge3": len(chords),
            "chord_groups_fully_detected_raw": chord_groups_raw_full,
            "chord_groups_fully_retained_after_cleanup": chord_groups_retained_full,
            "chord_notes_removed_true": sum(
                1
                for raw_index in removed_true
                for cluster in chords
                if raw_to_ref[raw_index] in cluster
            ),
            "raw_voice_count": len(raw_voices),
            "kept_voice_count": len(voice_counts_after),
            "reference_source_voice_count": reference_voice_count,
            "voices_lost_entirely": voices_lost,
            "raw_voice_note_counts": {
                str(voice): sum(1 for note in raw_notes if int(note.voice) == voice)
                for voice in raw_voices
            },
            "kept_voice_note_counts": voice_counts_after,
            "removed_true_by_voice": {
                str(voice): sum(
                    1 for j in removed_true if int(raw_notes[j].voice) == voice
                )
                for voice in raw_voices
            },
            "note_voice_labels_and_timing_preserved": bool(exact_subset and changed == 0),
            "changed_or_missing_survivor_count": int(changed),
            "removed_true_matched_notes_detail": removed_true_details,
        }
    return {
        "matching_definition": "exact MIDI pitch and absolute onset error <= 50 ms, one-to-one",
        "raw_detected_notes": len(raw_notes),
        "raw_matched_reference_notes": len(matched_raw),
        "raw_voice_count": len(raw_voices),
        "raw_voice_note_counts": {
            str(voice): sum(1 for note in raw_notes if int(note.voice) == voice)
            for voice in raw_voices
        },
        "chord_groups_reference_ge3": len(chords),
        "soft_reference_note_total": len(soft_reference),
        "ornament_reference_note_total": len(ornament_reference),
        "modes": per_mode,
    }


def _summarize_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"mode_metrics": {}, "cleanup_safety_totals": {}}
    for mode in AB_MODES:
        per_metric: dict[str, Any] = {}
        for key in METRIC_KEYS:
            values = [
                float(record["metrics_by_mode"][mode][key])
                for record in records
                if isinstance(record["metrics_by_mode"][mode].get(key), (int, float))
            ]
            if values:
                per_metric[key] = {
                    "mean": round(float(np.mean(values)), 5),
                    "median": round(float(np.median(values)), 5),
                    "min": round(float(np.min(values)), 5),
                    "max": round(float(np.max(values)), 5),
                    "count": len(values),
                }
        summary["mode_metrics"][mode] = per_metric
    for mode in ("light", "medium"):
        items = [record["safety"]["modes"][mode] for record in records]
        summary["cleanup_safety_totals"][mode] = {
            "removed_count_total": int(sum(item["removed_count"] for item in items)),
            "removed_true_matched_total": int(
                sum(item["removed_raw_notes_matched_to_reference"] for item in items)
            ),
            "removed_extra_total": int(sum(item["removed_extra_or_unmatched"] for item in items)),
            "suspect_marked_total": int(
                sum(
                    int(record["modes"][mode]["suspect_marked_count"])
                    for record in records
                )
            ),
            "cases_with_true_note_removed": [
                record["name"]
                for record in records
                if record["safety"]["modes"][mode][
                    "removed_raw_notes_matched_to_reference"
                ]
                > 0
            ],
            "soft_reference_removed_true_total": int(
                sum(item["soft_reference_removed_true"] for item in items)
            ),
            "ornament_reference_removed_true_total": int(
                sum(item["ornament_reference_removed_true"] for item in items)
            ),
            "chord_notes_removed_true_total": int(
                sum(item["chord_notes_removed_true"] for item in items)
            ),
            "all_surviving_notes_keep_exact_raw_timing_and_voice": all(
                bool(item["note_voice_labels_and_timing_preserved"]) for item in items
            ),
            "beat_f1_unchanged_in_all_cases": all(
                abs(float(item["beat_f1_delta_vs_off"])) < 1e-9 for item in items
            ),
            "recall_delta_min": round(
                min(float(item["recall_delta_vs_off"]) for item in items), 6
            )
            if items
            else 0.0,
        }
    return summary


def _evaluate_variant_metrics(
    reference: Sequence[NoteEvent],
    notes: Sequence[NoteEvent],
    reference_beats: Sequence[float],
    estimated_beats: Sequence[float],
) -> dict[str, Any]:
    return round_metrics(
        evaluate_transcription(
            reference,
            notes,
            reference_beats=list(reference_beats),
            estimated_beats=list(estimated_beats),
        )
    )


def _run_one_piano_case(
    *,
    name: str,
    title: str,
    description: str,
    category: str,
    audio_path: str | Path,
    reference_notes: Sequence[NoteEvent],
    reference_beats: Sequence[float],
    pedal_events: Sequence[Any],
    config: TranscriptionConfig,
    output: Path,
    synthetic: bool,
    metadata: dict[str, Any],
    annotation_midi: str | None = None,
) -> dict[str, Any]:
    run_dir = output / "runs" / name
    started = time.perf_counter()
    result = run_pipeline(audio_path, config=config, output_dir=run_dir)
    elapsed = time.perf_counter() - started
    raw_midi_path = result.files.get("raw_midi")
    raw_hash_before = _sha256_path(raw_midi_path)
    variants = compute_cleanup_variants(result)
    estimated_beats = (
        result.beat_grid.beat_times.tolist() if result.beat_grid is not None else []
    )
    reference_beats_list = [float(value) for value in reference_beats]
    metrics_by_mode = {
        mode: _evaluate_variant_metrics(
            reference_notes,
            variants[mode]["notes"],
            reference_beats_list,
            estimated_beats,
        )
        for mode in AB_MODES
    }
    safety = _safety_analysis(
        reference_notes,
        variants["off"]["notes"],
        variants,
        metrics_by_mode["off"],
        metrics_by_mode,
    )
    modes_payload: dict[str, Any] = {}
    for mode in AB_MODES:
        report = variants[mode]["report"]
        modes_payload[mode] = {
            "applied": bool(report.applied),
            "before_count": int(report.before_count),
            "after_count": int(report.after_count),
            "removed_count": int(report.removed_count),
            "suspect_marked_count": int(report.suspect_marked_count),
            "removed_by_code": dict(report.removed_by_code),
            "marked_by_code": dict(report.marked_by_code),
            "filtered_notes": [
                {
                    **dict(item),
                    "pitch_name": pitch_to_name(int(item["pitch"])),
                }
                for item in report.filtered_notes
            ],
            "marked_notes": [dict(item) for item in report.marked_notes],
            "note_stats": summarize_notes(variants[mode]["notes"]),
        }
    raw_hash_after = _sha256_path(raw_midi_path)
    raw_notes_equal_off = list(result.notes) == list(variants["off"]["notes"])
    raw_midi_unchanged = bool(
        raw_hash_before is not None and raw_hash_before == raw_hash_after
    )
    beat_grid_reused = all(
        variants[mode].get("beat_grid") is result.beat_grid for mode in AB_MODES
    )
    record: dict[str, Any] = {
        "name": name,
        "title": title,
        "category": category,
        "description": description,
        "data_kind": "synthetic" if synthetic else "real_piano_recording",
        "synthetic_ground_truth": bool(synthetic),
        "real_audio": not synthetic,
        "ground_truth_source": (
            "deterministic additive piano synthesis with exact labels + standard MIDI annotation"
            if synthetic
            else "ASAP performance MIDI note_on/off + ASAP human performance_beats, real MAESTRO v3.0.0 audio"
        ),
        "attribution": None if synthetic else PIANO_ATTRIBUTION_REAL,
        "license": None if synthetic else PIANO_LICENSE_REAL,
        "config": config.to_dict(),
        "model": {
            "backend": result.pitch_backend,
            "basic_pitch_onnx_model_id": (
                "basic_pitch_icassp2022_onnx"
                if config.mode is RecognitionMode.HIGH_ACCURACY
                else None
            ),
        },
        "elapsed_s": round(elapsed, 3),
        "engine_elapsed_s": result.diagnostics.get("elapsed_s"),
        "reference": {
            "descriptors": reference_descriptors(reference_notes, reference_beats, pedal_events),
            "metadata": metadata,
        },
        "reference_note_count": len(reference_notes),
        "raw_detected_note_count": len(result.notes),
        "estimated_beat_count": len(estimated_beats),
        "metrics_by_mode": metrics_by_mode,
        "modes": modes_payload,
        "safety": safety,
        "invariants": {
            "raw_midi_sha256_before": raw_hash_before,
            "raw_midi_sha256": raw_hash_after,
            "raw_midi_unchanged_by_cleanup_evidence": raw_midi_unchanged,
            "raw_notes_unchanged_by_cleanup_evidence": raw_notes_equal_off,
            "beat_grid_single_run_reused_for_all_modes": beat_grid_reused,
            "surviving_notes_exact_raw_subset_all_modes": all(
                bool(safety["modes"][mode]["note_voice_labels_and_timing_preserved"])
                for mode in ("light", "medium")
            ),
            "raw_equals_off": bool(
                raw_notes_equal_off and raw_midi_unchanged and beat_grid_reused
            ),
        },
        "mismatches_raw": _mismatch_examples(reference_notes, result.notes),
        "warnings": result.diagnostics.get("warnings", []),
        "annotation_midi": annotation_midi,
        "files": result.files,
    }
    return record


def _sha256_path(path: str | Path | None) -> str | None:
    if not path or not Path(path).is_file():
        return None
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def benchmark_piano_synthetic(
    output_dir: str | Path,
    *,
    base_config: TranscriptionConfig | None = None,
    case_names: Iterable[str] | None = None,
    progress: Any | None = None,
) -> dict[str, Any]:
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    base = base_config or TranscriptionConfig()
    cases = build_piano_suite(case_names)
    if not cases:
        raise ValueError(
            "No synthetic piano cases selected; pass at least one case name"
        )
    audio_dir = output / "audio"
    annotation_dir = output / "annotations"
    audio_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        if progress is not None:
            progress(index, len(cases), case.name, "start")
        values = base.to_dict()
        values.update(case.config_overrides)
        config = TranscriptionConfig.from_mapping(values)
        audio_path = audio_dir / f"{case.name}.wav"
        case.write_wav(audio_path)
        annotation = write_ground_truth_midi_with_labels(case, annotation_dir)
        record = _run_one_piano_case(
            name=case.name,
            title=case.title,
            description=case.description,
            category=case.category,
            audio_path=audio_path,
            reference_notes=case.reference_notes(),
            reference_beats=case.beat_times,
            pedal_events=case.pedal_events,
            config=config,
            output=output,
            synthetic=True,
            metadata=case.metadata,
            annotation_midi=annotation["midi"],
        )
        records.append(record)
        if progress is not None:
            progress(index, len(cases), case.name, "done")
    return {
        "report_type": "piano_synthetic_regression",
        "data_kind": "synthetic",
        "created_at": utc_now_iso(),
        "engine_version": __version__,
        "platform": platform.platform(),
        "license": "Generated locally in this repository; no external audio or labels.",
        "warning": (
            f"These {len(records)} cases are deterministic additive piano-like synthetic mixtures with exact "
            "generated labels and standard MIDI annotation files. They test regression and cleanup "
            "safety; they are not real recordings and are never averaged with the real piano group."
        ),
        "metric_definition": (
            "Note Precision/Recall/F1: exact MIDI pitch and absolute onset error <= 50 ms, "
            "one-to-one maximum matching; offsets are measured separately on matched pairs. "
            "Beat F1: one-to-one match within +/-70 ms against the prepared beat reference."
        ),
        "categories_required": dict(PIANO_REQUIRED_CATEGORIES),
        "case_count": len(records),
        "summary": _summarize_records(records),
        "cases": records,
    }


def benchmark_piano_real(
    output_dir: str | Path,
    *,
    config: TranscriptionConfig | None = None,
    fixture_names: Iterable[str] | None = None,
    fixture_root: str | Path | None = None,
    progress: Any | None = None,
) -> dict[str, Any]:
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg = config or TranscriptionConfig()
    available = available_real_piano_fixtures(fixture_root)
    requested = list(fixture_names) if fixture_names is not None else list(available)
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise ValueError(
            f"Unknown or unavailable real piano fixture(s): {unknown}; available/valid names: {available}"
        )
    if not requested:
        raise ValueError(
            "No real piano fixtures available; see benchmark_data/piano/real/README.md"
        )
    records: list[dict[str, Any]] = []
    for index, name in enumerate(requested):
        if progress is not None:
            progress(index, len(requested), name, "start")
        fixture = load_real_piano_fixture(name, fixture_root)
        record = _run_one_piano_case(
            name=fixture.name,
            title=f"{fixture.composer} · {fixture.title}",
            description=(
                "MAESTRO v3.0.0 real solo piano recording; standard MIDI performance annotation "
                "with sustain pedal CC64; human ASAP performance beat annotations."
            ),
            category="real_piano_recording",
            audio_path=fixture.audio_path,
            reference_notes=fixture.reference_notes(),
            reference_beats=fixture.beat_times,
            pedal_events=fixture.pedal_events,
            config=cfg,
            output=output,
            synthetic=False,
            metadata=fixture.metadata,
            annotation_midi=fixture.midi_path,
        )
        record["fixture"] = fixture.summary()
        records.append(record)
        if progress is not None:
            progress(index, len(requested), name, "done")
    split_counts: dict[str, int] = {}
    for record in records:
        split = str(record["fixture"].get("maestro_split", "unknown"))
        split_counts[split] = split_counts.get(split, 0) + 1
    split_text = ", ".join(
        f"{split}={count}" for split, count in sorted(split_counts.items())
    )
    return {
        "report_type": "piano_real_regression",
        "data_kind": "real_piano_recordings",
        "created_at": utc_now_iso(),
        "engine_version": __version__,
        "platform": platform.platform(),
        "license": PIANO_LICENSE_REAL,
        "attribution": PIANO_ATTRIBUTION_REAL,
        "warning": (
            "Real acoustic piano recordings from MAESTRO v3.0.0 with ASAP performance MIDI and human "
            "beat annotations. Not synthetic, not mixed with synthetic averages, and not a commercial "
            "multi-instrument mix. MIDI note_off is key release; sustain-pedal ringing extends acoustic "
            "offsets and is reported as offset error. Selected MAESTRO splits: "
            f"{split_text}. These bundled fixtures are regression fixtures, not an independent "
            "held-out test split."
        ),
        "metric_definition": (
            "Note Precision/Recall/F1: exact MIDI pitch and absolute onset error <= 50 ms, "
            "one-to-one maximum matching; offsets are measured separately on matched pairs. "
            "Beat F1: one-to-one match within +/-70 ms against ASAP human performance_beats."
        ),
        "fixture_count": len(records),
        "summary": _summarize_records(records),
        "fixtures": records,
    }


def run_piano_regression(
    output_dir: str | Path,
    *,
    suite: str = "all",
    base_config: TranscriptionConfig | None = None,
    case_names: Iterable[str] | None = None,
    fixture_names: Iterable[str] | None = None,
    fixture_root: str | Path | None = None,
    progress: Any | None = None,
) -> dict[str, Any]:
    """Run synthetic and/or real piano groups, keep groups strictly separate."""

    if suite not in {"all", "synthetic", "real"}:
        raise ValueError("suite must be one of: all, synthetic, real")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    base = base_config or TranscriptionConfig()
    report: dict[str, Any] = {
        "report_type": "piano_regression",
        "created_at": utc_now_iso(),
        "engine_version": __version__,
        "platform": platform.platform(),
        "warning": (
            "Synthetic and real piano groups are reported separately and are never pooled into one average."
        ),
        "synthetic": None,
        "real": None,
        "hardware": hardware_snapshot(),
    }
    if suite in {"all", "synthetic"}:
        report["synthetic"] = benchmark_piano_synthetic(
            output,
            base_config=base,
            case_names=case_names,
            progress=progress,
        )
    if suite in {"all", "real"}:
        report["real"] = benchmark_piano_real(
            output,
            config=base,
            fixture_names=fixture_names,
            fixture_root=fixture_root,
            progress=progress,
        )
    write_json(output / "piano_results.json", report)
    atomic_write_text(output / "piano_report.md", render_piano_markdown(report))
    return report


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _metrics_table(records: Sequence[dict[str, Any]], mode: str) -> list[str]:
    lines = [
        "| 用例 | 标注音符 | 检出音符 | Precision | Recall | F1 | Onset 平均误差 ms | Offset 平均误差 ms | Beat F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in records:
        m = record["metrics_by_mode"][mode]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{record['title']} (`{record['name']}`)",
                    str(record["reference_note_count"]),
                    str(record["modes"][mode]["after_count"]),
                    _fmt(m.get("note_precision")),
                    _fmt(m.get("note_recall")),
                    _fmt(m.get("note_f1")),
                    _fmt(m.get("onset_error_ms_mean"), 1),
                    _fmt(m.get("offset_error_ms_mean"), 1),
                    _fmt(m.get("beat_f1")),
                ]
            )
            + " |"
        )
    return lines


def _summary_table(group: dict[str, Any]) -> list[str]:
    lines = [
        "| 清理模式 | Precision 均值 | Recall 均值 | F1 均值 | Onset MAE 均值 ms | Offset MAE 均值 ms | Beat F1 均值 | 过滤总数 | 过滤到已匹配真实音符 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in AB_MODES:
        metrics = group["summary"]["mode_metrics"][mode]
        if mode == "off":
            removed = 0
            true_removed = 0
        else:
            totals = group["summary"]["cleanup_safety_totals"][mode]
            removed = totals["removed_count_total"]
            true_removed = totals["removed_true_matched_total"]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{mode}`",
                    _fmt(metrics["note_precision"]["mean"]),
                    _fmt(metrics["note_recall"]["mean"]),
                    _fmt(metrics["note_f1"]["mean"]),
                    _fmt(metrics["onset_error_ms_mean"]["mean"], 1),
                    _fmt(metrics["offset_error_ms_mean"]["mean"], 1),
                    _fmt(metrics["beat_f1"]["mean"]),
                    str(removed),
                    str(true_removed),
                ]
            )
            + " |"
        )
    return lines


def _safety_table(records: Sequence[dict[str, Any]]) -> list[str]:
    lines = [
        "| 用例 | 模式 | 原始→清理后 | 过滤（真/额外） | 疑似保留 | Recall Δ | Precision Δ | F1 Δ | 声部 off→mode | 保留音符时间/音高/力度/声部完全一致 | 真音符被删明细 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for record in records:
        for mode in ("light", "medium"):
            mode_info = record["modes"][mode]
            safety = record["safety"]["modes"][mode]
            details = safety["removed_true_details"]
            detail_text = "; ".join(
                f"{item['pitch_name']}@{item['raw_start_s']:.3f}s({','.join(item['codes'])})"
                for item in details
            ) or "无"
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{record['name']}`",
                        f"`{mode}`",
                        f"{record['raw_detected_note_count']}→{mode_info['after_count']}",
                        f"{safety['removed_raw_notes_matched_to_reference']}/{safety['removed_extra_or_unmatched']}",
                        str(mode_info["suspect_marked_count"]),
                        f"{safety['recall_delta_vs_off']:+.4f}",
                        f"{safety['precision_delta_vs_off']:+.4f}",
                        f"{safety['f1_delta_vs_off']:+.4f}",
                        f"{safety['raw_voice_count']}→{safety['kept_voice_count']}",
                        "是" if safety["note_voice_labels_and_timing_preserved"] else "否",
                        detail_text,
                    ]
                )
                + " |"
            )
    return lines


def _describe_config(record: dict[str, Any]) -> str:
    config = record.get("config") or {}
    mode = str(config.get("mode", "unknown"))
    mode_label = {
        "high_accuracy": "高精度（Basic Pitch ONNX）",
        "fast": "快速（内置 CQT 谐波 KL-NMF）",
    }.get(mode, mode)
    threshold = config.get("pitch_confidence_threshold")
    min_duration = config.get("min_note_duration_s")
    duration_text = (
        f"{float(min_duration) * 1000.0:.0f} ms"
        if isinstance(min_duration, (int, float))
        else "未知"
    )
    voices = config.get("voice_count")
    return (
        f"识别模式={mode_label}，音高阈值={threshold}，最短音符={duration_text}，"
        f"量化={config.get('quantization', 'unknown')}，"
        f"声部数={voices if voices is not None else '自动'}，"
        f"清理默认={config.get('cleanup_mode', 'unknown')}，"
        f"设备={config.get('device', 'unknown')}"
    )


def _config_markdown_line(records: Sequence[dict[str, Any]]) -> str:
    configurations = sorted({_describe_config(record) for record in records})
    if len(configurations) == 1:
        return (
            f"- 实际配置：{configurations[0]}。每个用例只识别一次；"
            "off/light/medium 由该次证据重新计算清理变体。"
        )
    return (
        "- 实际配置：本次用例使用了多个配置（逐用例的 `config` 字段见 "
        "`piano_results.json`）；每个用例只识别一次，三种清理模式共用该次证据。"
    )


def render_piano_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 钢琴专项回归测试报告",
        "",
        f"- 生成时间：{report['created_at']}",
        f"- 引擎版本：{report['engine_version']}",
        f"- 平台：{report['platform']}",
        "",
        "> 合成测试与真实钢琴录音严格分组统计，**不混合、不报告跨组合并均值**。",
        "> 指标定义：音符匹配为精确 MIDI 音高且起始绝对误差 ≤ 50 ms 的一对一最大匹配；"
        "Onset/Offset Error 为匹配音符的绝对误差均值（ms）；Beat F1 为 ±70 ms 一对一匹配。",
        "",
    ]
    synthetic = report.get("synthetic")
    if synthetic is not None:
        lines.extend(
            [
                f"## 一、合成钢琴测试集（{synthetic['case_count']} 类，确定性合成 + 标准 MIDI 标注）",
                "",
                f"- 用例数：{synthetic['case_count']}；数据来源：确定性加性谐波钢琴合成，"
                "标签为构造真值并同步写出标准 MIDI 标注文件。",
                "- **这不是真实录音**；只用于功能回归与清理安全性验证，不能外推到商业录音。",
                "",
                _config_markdown_line(synthetic["cases"]),
                "",
                "### 1.1 各用例指标（按清理模式分表）",
                "",
            ]
        )
        for mode, heading in (
            ("off", "原始 / off（未清理基线）"),
            ("light", "默认 light（轻度）"),
            ("medium", "medium（中度）"),
        ):
            lines.extend([f"#### {heading}", ""])
            lines.extend(_metrics_table(synthetic["cases"], mode))
            lines.append("")
        lines.extend(["### 1.2 合成组汇总（仅合成用例内部平均）", ""])
        lines.extend(_summary_table(synthetic))
        lines.extend(["", "### 1.3 合成组清理安全性逐用例检查", ""])
        lines.extend(_safety_table(synthetic["cases"]))
        lines.extend(
            [
                "",
                "说明：`过滤（真/额外）` 中“真”= 在 off 基线中与标注音高/起点（≤50 ms）匹配的"
                "检测音符被该模式删除；“额外”= 未匹配到标注的多余检测被删除。"
                "所有保留音符的 pitch/start/end/velocity/voice 与原始检测逐一相等，"
                "节拍网格与变体共用同一次识别结果，因此 Beat F1 与 onset/offset 对保留音符不变。",
                "",
            ]
        )
    real = report.get("real")
    if real is not None:
        split_counts: dict[str, int] = {}
        for record in real["fixtures"]:
            split = str(record["fixture"].get("maestro_split", "unknown"))
            split_counts[split] = split_counts.get(split, 0) + 1
        split_text = "、".join(
            f"{split} {count} 段" for split, count in sorted(split_counts.items())
        )
        lines.extend(
            [
                "## 二、真实钢琴录音测试（MAESTRO v3.0.0 + ASAP 人工拍点）",
                "",
                f"- 夹具数：{real['fixture_count']}；来源：MAESTRO v3.0.0 真实独奏钢琴录音；"
                "音符标注为 ASAP performance MIDI（note_on/note_off + CC64 延音踏板），"
                "拍点标注为 ASAP 人工 `performance_beats`。",
                f"- 许可与署名：{real['license']} — {real['attribution']}",
                f"- MAESTRO splits：{split_text}；这些是随仓库提供的可复现回归夹具，"
                "**不是独立的 held-out test split**。",
                "- 真实音频仅做单声道混合与 22050 Hz 重采样，不裁剪、不平移时间；"
                "原始 MAESTRO 成员与 SHA256 记录在 `benchmark_data/piano/real/manifest.json`。",
                "",
                _config_markdown_line(real["fixtures"]),
                "",
                "### 2.1 真实夹具描述（来自标注 MIDI / ASAP 拍点）",
                "",
                "| 夹具 | 作曲家/曲目 | 标注音符 | 最大同时发声 | 力度范围 | 最短/中位/最长音 ms | 同时起音≥3 组 | 踏板事件 | 拍点数 | 拍间隔范围 s |",
                "| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for record in real["fixtures"]:
            d = record["reference"]["descriptors"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{record['name']}`",
                        f"{record['fixture']['composer']} · {record['fixture']['title']}",
                        str(d["note_count"]),
                        str(d["max_polyphony"]),
                        f"{d['velocity_min']}–{d['velocity_max']}",
                        f"{_fmt(d['duration_ms_min'], 1)} / {_fmt(d['duration_ms_median'], 1)} / {_fmt(d['duration_ms_max'], 1)}",
                        str(d["simultaneous_onset_groups_ge3"]),
                        str(d["pedal_event_count"]),
                        str(d["beat_count"]),
                        f"{_fmt(d['beat_interval_min_s'])}–{_fmt(d['beat_interval_max_s'])}",
                    ]
                )
                + " |"
            )
        lines.extend(["", "### 2.2 各真实夹具指标（按清理模式分表）", ""])
        for mode, heading in (
            ("off", "原始 / off（未清理基线）"),
            ("light", "默认 light（轻度）"),
            ("medium", "medium（中度）"),
        ):
            lines.extend([f"#### {heading}", ""])
            lines.extend(_metrics_table(real["fixtures"], mode))
            lines.append("")
        lines.extend(["### 2.3 真实组汇总（仅真实钢琴夹具内部平均）", ""])
        lines.extend(_summary_table(real))
        lines.extend(["", "### 2.4 真实组清理安全性逐夹具检查", ""])
        lines.extend(_safety_table(real["fixtures"]))
        lines.extend(["", real["warning"], ""])
    lines.extend(["## 三、清理安全性结论与已知局限", ""])
    if synthetic is not None:
        for mode in ("light", "medium"):
            totals = synthetic["summary"]["cleanup_safety_totals"][mode]
            lines.append(
                f"- 合成组实测 `{mode}`：过滤 {totals['removed_count_total']} 个检测音符，"
                f"其中已匹配真实标注 {totals['removed_true_matched_total']} 个、"
                f"未匹配额外音符 {totals['removed_extra_total']} 个；"
                f"弱音被删 {totals['soft_reference_removed_true_total']} 个、"
                f"装饰音被删 {totals['ornament_reference_removed_true_total']} 个、"
                f"和弦内真实音被删 {totals['chord_notes_removed_true_total']} 个；"
                f"疑似保留 {totals['suspect_marked_total']} 个。"
            )
    if real is not None:
        for mode in ("light", "medium"):
            totals = real["summary"]["cleanup_safety_totals"][mode]
            cases = "、".join(f"`{name}`" for name in totals["cases_with_true_note_removed"]) or "无"
            lines.append(
                f"- 真实组实测 `{mode}`：过滤 {totals['removed_count_total']} 个检测音符，"
                f"其中已匹配真实标注 {totals['removed_true_matched_total']} 个、"
                f"未匹配额外音符 {totals['removed_extra_total']} 个；"
                f"弱音被删 {totals['soft_reference_removed_true_total']} 个、"
                f"和弦内真实音被删 {totals['chord_notes_removed_true_total']} 个；"
                f"Recall 相对 off 最小变化 {totals['recall_delta_min']:+.5f}；"
                f"出现真实匹配音符被删的夹具：{cases}。"
            )
        if (real["summary"]["cleanup_safety_totals"]["light"]["removed_true_matched_total"] > 0
                or real["summary"]["cleanup_safety_totals"]["medium"]["removed_true_matched_total"] > 0):
            light_totals = real["summary"]["cleanup_safety_totals"]["light"]
            medium_totals = real["summary"]["cleanup_safety_totals"]["medium"]
            light_cases = "、".join(light_totals["cases_with_true_note_removed"]) or "无"
            medium_cases = "、".join(medium_totals["cases_with_true_note_removed"]) or "无"
            lines.append(
                "- **已发现的基线局限（本阶段未改清理规则）**：真实组中默认 `light` 删除了 "
                f"{light_totals['removed_true_matched_total']} 个已匹配音符（{light_cases}）；"
                f"`medium` 删除了 {medium_totals['removed_true_matched_total']} 个已匹配音符"
                f"（{medium_cases}）；逐音时间/音高/原因见上表。"
                "合成钢琴用例的弱音、装饰音、和弦在 `light`/`medium` 下均未被误删；"
                "真实组召回损失很小但并非为零，自动清理结果仍需人工听辨复核。"
            )
    lines.extend(
        [
            "- 清理模块不修改任何音符：所有保留音符的起止时间、音高、力度、声部与原始结果完全一致；"
            "`raw.mid`、`notes_raw.json`、节拍网格不随清理模式改变，`cleaned.mid` 为独立副本。",
            "- 弱音、装饰音、和弦、密集复调、长音重叠等专项用例的逐音删除明细见上表；"
            "任何被删的真实匹配音符都会在该表逐一列出，而不只给平均值。",
            "- 当清理调用缺少足够音频证据（CQT 基频能量网格或音高专属 onset 激活网格缺失/为空/"
            "形状错误/含非有限值）时，清理只保留并标记 `suspect_*`，不执行删除；"
            "正常流水线始终提供两套网格，因此既有 off/light/medium 阈值与判定公式保持不变。",
            "- 真实录音的 Offset Error 按标准 MIDI 的键释放（note_off）计；真实钢琴延音踏板会让"
            "声音持续到抬踏板，因此有踏板的真实片段 Offset Error 天然偏大，这是标注语义与"
            "声学尾音的差异，不是清理改变了音符时间。",
            "- 合成钢琴是固定加法谐波模型（有限泛音、固定衰减、无击弦噪声/击弦共鸣），"
            "十类合成成绩不能证明真实录音准确率；真实夹具只有 3 段独奏古典钢琴，"
            "也不等于流行钢琴混音、多乐器混音或所有演奏风格。",
            "- 真实音符的力度/延音时间来自 Disklavier/ASAP 标注，踏板下的实际发声衰减、"
            "记谱时值与音频起音存在标注误差；Beat F1 仅表示与 ASAP 人工拍点的一致性。",
            "",
            "## 四、复现命令",
            "",
            "```powershell",
            r".\.venv\Scripts\python.exe -m transcription_engine piano-benchmark --suite all --output-dir outputs\piano_regression",
            r".\.venv\Scripts\python.exe -m transcription_engine piano-benchmark --suite synthetic --output-dir outputs\piano_synthetic",
            r".\.venv\Scripts\python.exe -m transcription_engine piano-benchmark --suite real --output-dir outputs\piano_real",
            "```",
            "",
        ]
    )
    return "\n".join(lines)
