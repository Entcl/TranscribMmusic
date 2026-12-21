"""Deterministic labelled synthetic mixtures for engine verification.

These cases are generated, not real recordings.  Their value is that the exact
note and beat ground truth is known; performance on them does not establish
real-music accuracy.  A separate real GuitarSet fixture is wired into the
benchmark tool for that reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.signal import fftconvolve

from .models import NoteEvent

DEFAULT_SR = 22050

INSTRUMENT_PRESETS: dict[str, dict[str, Any]] = {
    "piano": {
        "partials": [(1, 1.0), (2, 0.50), (3, 0.25), (4, 0.12), (5, 0.07), (6, 0.04)],
        "attack_s": 0.003,
        "decay_s": 2.2,
        "release_s": 0.07,
        "gain": 1.0,
    },
    "guitar": {
        "partials": [(1, 1.0), (2, 0.45), (3, 0.20), (4, 0.10), (5, 0.05)],
        "attack_s": 0.002,
        "decay_s": 0.85,
        "release_s": 0.04,
        "gain": 1.0,
    },
    "bass": {
        "partials": [(1, 1.0), (2, 0.28), (3, 0.12), (4, 0.05)],
        "attack_s": 0.004,
        "decay_s": 2.8,
        "release_s": 0.07,
        "gain": 1.45,
    },
    "flute": {
        "partials": [(1, 1.0), (2, 0.12), (3, 0.06), (4, 0.02)],
        "attack_s": 0.025,
        "decay_s": None,
        "release_s": 0.08,
        "vibrato_hz": 4.8,
        "vibrato_depth": 0.0025,
        "gain": 0.95,
    },
    "organ": {
        "partials": [(1, 1.0), (2, 0.30), (3, 0.20), (4, 0.10)],
        "attack_s": 0.012,
        "decay_s": None,
        "release_s": 0.08,
        "gain": 0.9,
    },
}


@dataclass
class SyntheticCase:
    name: str
    title: str
    description: str
    audio: np.ndarray
    sample_rate: int
    notes: list[NoteEvent]
    beat_times: np.ndarray
    duration_s: float
    config_overrides: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def reference_notes(self) -> list[NoteEvent]:
        return [note.copy_with() for note in self.notes]

    def beat_grid_reference(self):
        from .beat_tracking import BeatGrid

        return BeatGrid(
            bpm=float(60.0 / np.median(np.diff(self.beat_times)))
            if len(self.beat_times) > 1
            else 120.0,
            beat_times=np.asarray(self.beat_times, dtype=np.float64),
            source="synthetic_ground_truth",
            metadata={"case": self.name},
        )

    def write_wav(self, path) -> str:
        import soundfile as sf
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), self.audio, self.sample_rate, subtype="FLOAT")
        return str(path)


def _midi_to_hz(pitch: float) -> float:
    return 440.0 * 2.0 ** ((float(pitch) - 69.0) / 12.0)


def _note_wave(
    pitch: int,
    duration_s: float,
    sample_rate: int,
    preset: dict[str, Any],
    velocity: int,
) -> np.ndarray:
    length = max(1, int(round(duration_s * sample_rate)))
    time = np.arange(length, dtype=np.float64) / sample_rate
    attack = max(0.001, float(preset.get("attack_s", 0.005)))
    release = min(float(preset.get("release_s", 0.04)), duration_s * 0.45)
    envelope = np.minimum(1.0, time / attack)
    envelope = envelope * np.clip((duration_s - time) / max(release, 1e-4), 0.0, 1.0)
    decay = preset.get("decay_s")
    if decay:
        envelope *= np.exp(-time / float(decay))
    frequency = _midi_to_hz(pitch)
    if preset.get("vibrato_hz"):
        depth = float(preset.get("vibrato_depth", 0.0025))
        rate = float(preset["vibrato_hz"])
        vibrato = 1.0 + depth * np.sin(2.0 * np.pi * rate * time) * np.minimum(1.0, time / 0.15)
        phase = 2.0 * np.pi * np.cumsum(frequency * vibrato) / sample_rate
    else:
        phase = 2.0 * np.pi * frequency * time
    partials = preset["partials"]
    normalization = sum(float(amplitude) for _harmonic, amplitude in partials)
    wave = np.zeros(length, dtype=np.float64)
    for harmonic, amplitude in partials:
        partial_frequency = frequency * harmonic
        if partial_frequency >= sample_rate * 0.48:
            continue
        wave += (float(amplitude) / normalization) * np.sin(harmonic * phase + 0.13 * harmonic)
    velocity_gain = (max(1.0, float(velocity)) / 90.0) ** 1.15
    return (
        wave
        * envelope
        * float(preset.get("gain", 1.0))
        * velocity_gain
        * 0.34
    ).astype(np.float32)


def render_notes(
    notes: Sequence[NoteEvent],
    duration_s: float,
    *,
    sample_rate: int = DEFAULT_SR,
    instrument_by_voice: dict[int, str] | None = None,
    default_instrument: str = "piano",
    reverb: bool = False,
    noise_snr_db: float | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Additively synthesize harmonic notes with exact notated boundaries."""
    instrument_by_voice = instrument_by_voice or {}
    mix = np.zeros(max(1, int(round(duration_s * sample_rate))), dtype=np.float32)
    for note in notes:
        preset_name = instrument_by_voice.get(int(note.voice), default_instrument)
        if preset_name not in INSTRUMENT_PRESETS:
            raise KeyError(f"unknown synthetic instrument preset: {preset_name}")
        wave = _note_wave(
            note.pitch,
            note.duration,
            sample_rate,
            INSTRUMENT_PRESETS[preset_name],
            note.velocity,
        )
        start = max(0, int(round(note.start * sample_rate)))
        end = min(len(mix), start + len(wave))
        if end > start:
            mix[start:end] += wave[: end - start]
    rng = np.random.default_rng(int(seed))
    if noise_snr_db is not None and float(np.max(np.abs(mix))) > 0:
        signal_power = float(np.mean(mix.astype(np.float64) ** 2))
        noise_power = signal_power / (10.0 ** (float(noise_snr_db) / 10.0))
        mix = (mix + rng.standard_normal(len(mix)).astype(np.float32) * np.sqrt(noise_power)).astype(np.float32)
    if reverb:
        tail_s = 0.9
        tail = int(round(tail_s * sample_rate))
        impulse_time = np.arange(tail, dtype=np.float64) / sample_rate
        impulse = rng.standard_normal(tail) * np.exp(-impulse_time / 0.30)
        impulse[0] = 0.0
        impulse /= max(float(np.sqrt(np.sum(impulse**2))), 1e-9)
        # render_notes always returns exactly ``duration_s`` samples; callers
        # that want an audible reverb tail include it in duration_s.
        dry = mix
        wet = fftconvolve(mix, impulse.astype(np.float32))[: len(dry)]
        if len(wet) < len(dry):
            wet = np.pad(wet, (0, len(dry) - len(wet)))
        mix = (0.92 * dry + 0.32 * wet).astype(np.float32)
    peak = float(np.max(np.abs(mix)))
    if peak > 0:
        mix = (mix * (0.90 / peak)).astype(np.float32)
    return mix


def _beats_constant(start: float, bpm: float, end_time: float) -> np.ndarray:
    period = 60.0 / bpm
    count = int(np.floor((end_time - start) / period + 1e-9)) + 1
    return start + np.arange(max(0, count), dtype=np.float64) * period


def _note(
    pitch: int,
    start: float,
    end: float,
    voice: int = 0,
    velocity: int = 90,
    confidence: float = 1.0,
) -> NoteEvent:
    return NoteEvent(
        pitch=pitch,
        start=float(start),
        end=float(end),
        voice=int(voice),
        velocity=int(velocity),
        confidence=confidence,
        source="synthetic_truth",
    )


def _single_melody() -> SyntheticCase:
    bpm, start = 100.0, 0.2
    period = 60.0 / bpm
    pitches = [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 64]
    notes = [
        _note(pitch, start + index * period, start + (index + 1) * period - 0.035)
        for index, pitch in enumerate(pitches)
    ]
    end_time = max(note.end for note in notes) + 0.28
    beats = _beats_constant(start, bpm, end_time)
    audio = render_notes(notes, end_time, default_instrument="piano", seed=1)
    return SyntheticCase(
        name="single_melody",
        title="单音旋律",
        description="100 BPM，相邻半/全音级进的 12 音单声部钢琴旋律。",
        audio=audio,
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=beats,
        duration_s=end_time,
        metadata={"ground_truth": "synthetic_additive", "expected_voice_count": 1},
    )


def _piano_chords() -> SyntheticCase:
    bpm, start = 120.0, 0.2
    progression = [
        [60, 64, 67],
        [55, 59, 62, 67],
        [57, 60, 64],
        [53, 57, 60, 65],
    ]
    notes: list[NoteEvent] = []
    for chord_index in range(8):
        pitches = progression[chord_index // 2]
        offset = chord_index * 0.5
        chord_start = start + offset
        for pitch in pitches:
            notes.append(
                _note(
                    pitch,
                    chord_start,
                    chord_start + 0.42,
                    velocity=92 if chord_index % 2 == 0 else 80,
                )
            )
    end_time = max(note.end for note in notes) + 0.28
    beats = _beats_constant(start, bpm, end_time)
    audio = render_notes(notes, end_time, default_instrument="piano", seed=2)
    return SyntheticCase(
        name="piano_chords",
        title="钢琴和弦",
        description="120 BPM，每拍重新起音的三至四音和弦，C/G/Am/F 每两拍换一次。",
        audio=audio,
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=beats,
        duration_s=end_time,
        metadata={"ground_truth": "synthetic_additive", "expected_voice_count": 4},
    )


def _bass_with_chords() -> SyntheticCase:
    start = 0.2
    bass_pitches = [36, 43, 45, 41]
    chord_sets = [
        [60, 64, 67],
        [59, 62, 67],
        [57, 60, 64],
        [60, 65, 69],
    ]
    notes: list[NoteEvent] = []
    for bar in range(4):
        bar_start = start + bar * 1.0
        notes.append(_note(bass_pitches[bar], bar_start, bar_start + 0.94, voice=2, velocity=92))
        for chord_index in range(2):
            for pitch in chord_sets[bar]:
                notes.append(
                    _note(
                        pitch,
                        bar_start + chord_index * 0.5,
                        bar_start + chord_index * 0.5 + 0.42,
                        voice=0 if pitch >= 64 else 1,
                        velocity=80,
                    )
                )
    end_time = max(note.end for note in notes) + 0.28
    beats = _beats_constant(start, 120.0, end_time)
    audio = render_notes(notes, end_time, default_instrument="piano", seed=3)
    return SyntheticCase(
        name="bass_with_chords",
        title="低音加右手和弦",
        description="120 BPM，C2/G2/A2/F2 低音与每拍/半拍进入的三音和弦同时发声。",
        audio=audio,
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=beats,
        duration_s=end_time,
        metadata={"ground_truth": "synthetic_additive", "expected_voice_count": 4},
    )


def _polyphonic_counterpoint() -> SyntheticCase:
    start = 0.2
    soprano_pitches = [72, 74, 76, 77, 79, 76, 74, 72, 76, 74]
    notes: list[NoteEvent] = []
    for index, pitch in enumerate(soprano_pitches):
        notes.append(
            _note(pitch, start + index * 0.5, start + index * 0.5 + 0.44, voice=0, velocity=92)
        )
    alto = [
        (64, 0.0, 1.0),
        (62, 0.95, 0.95),
        (65, 1.7, 0.75),
        (64, 2.45, 0.9),
        (60, 3.2, 1.0),
        (62, 3.95, 0.6),
        (64, 4.5, 0.8),
    ]
    bass = [
        (48, 0.0, 1.45),
        (43, 0.9, 1.45),
        (45, 2.35, 1.35),
        (41, 3.7, 1.2),
        (48, 4.9, 0.65),
    ]
    for pitch, offset, duration in alto:
        notes.append(_note(pitch, start + offset, start + offset + duration, voice=1, velocity=84))
    for pitch, offset, duration in bass:
        notes.append(_note(pitch, start + offset, start + offset + duration, voice=2, velocity=88))
    end_time = max(note.end for note in notes) + 0.28
    beats = _beats_constant(start, 120.0, end_time)
    audio = render_notes(notes, end_time, default_instrument="piano", seed=4)
    return SyntheticCase(
        name="polyphonic_counterpoint",
        title="多声部复调",
        description="120 BPM，三个独立节奏线条：八分音符高声部、中声部与低音长音。",
        audio=audio,
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=beats,
        duration_s=end_time,
        metadata={"ground_truth": "synthetic_additive", "expected_voice_count": 3},
    )


def _fast_notes() -> SyntheticCase:
    bpm, start = 132.0, 0.2
    period = 60.0 / bpm
    pitches = [72, 74, 76, 79, 76, 74, 72, 74, 76, 79, 81, 79, 76, 74, 72, 74]
    notes = [
        _note(
            pitch,
            start + index * period / 4,
            start + index * period / 4 + 0.085,
            velocity=94 if index % 4 == 0 else 78,
        )
        for index, pitch in enumerate(pitches * 2)
    ]
    end_time = max(note.end for note in notes) + 0.26
    beats = _beats_constant(start, bpm, end_time)
    audio = render_notes(notes, end_time, default_instrument="guitar", seed=5)
    return SyntheticCase(
        name="fast_notes",
        title="快速音符",
        description="132 BPM，32 个十六分音符拨弦乐句（约 113.6 ms/音）。",
        audio=audio,
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=beats,
        duration_s=end_time,
        config_overrides={"min_note_duration_s": 0.035},
        metadata={"ground_truth": "synthetic_additive", "expected_voice_count": 1},
    )


def _syncopation() -> SyntheticCase:
    bpm, start = 110.0, 0.2
    period = 60.0 / bpm
    beat_positions = [0.0, 0.5, 1.5, 2.0, 2.5, 3.5, 4.0, 5.0, 5.5, 6.5, 7.0, 7.5]
    durations_beats = [0.25, 0.5, 0.25, 0.25, 0.5, 0.25, 0.5, 0.25, 0.25, 0.5, 0.25, 0.4]
    pitches = [72, 74, 76, 77, 79, 76, 74, 72, 76, 79, 81, 79]
    notes = [
        _note(
            pitch,
            start + beat * period,
            start + beat * period + duration * period - 0.015,
            velocity=96 if abs(beat - round(beat)) < 1e-9 else 78,
        )
        for pitch, beat, duration in zip(pitches, beat_positions, durations_beats)
    ]
    end_time = max(note.end for note in notes) + 0.25
    beats = _beats_constant(start, bpm, end_time)
    audio = render_notes(notes, end_time, default_instrument="guitar", seed=6)
    return SyntheticCase(
        name="syncopation",
        title="切分音",
        description="110 BPM，八分/十六分切分与跨拍延音混合，不强制落在强拍。",
        audio=audio,
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=beats,
        duration_s=end_time,
        metadata={"ground_truth": "synthetic_additive", "expected_voice_count": 1},
    )


def _triplets() -> SyntheticCase:
    bpm, start = 120.0, 0.2
    period = 60.0 / bpm
    pitches = [72, 74, 76, 74, 76, 79, 76, 79, 81, 79, 76, 74, 72, 74, 76, 77, 79, 76]
    notes: list[NoteEvent] = []
    for index, pitch in enumerate(pitches):
        note_start = start + index * period / 3.0
        notes.append(
            _note(
                pitch,
                note_start,
                note_start + period / 3.0 * 0.82,
                velocity=95 if index % 3 == 0 else 80,
            )
        )
    end_time = max(note.end for note in notes) + 0.25
    beats = _beats_constant(start, bpm, end_time)
    audio = render_notes(notes, end_time, default_instrument="piano", seed=7)
    return SyntheticCase(
        name="triplets",
        title="三连音",
        description="120 BPM，每拍三个等分的 18 音三连音旋律。",
        audio=audio,
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=beats,
        duration_s=end_time,
        config_overrides={"min_note_duration_s": 0.035},
        metadata={"ground_truth": "synthetic_additive", "expected_voice_count": 1},
    )


def _tempo_ramp() -> SyntheticCase:
    start = 0.2
    target_end = 7.8
    beat_times = [start]
    while beat_times[-1] < target_end:
        current = beat_times[-1]
        fraction = min(1.0, max(0.0, (current - start) / (target_end - start)))
        bpm_now = 90.0 + 50.0 * fraction
        beat_times.append(current + 60.0 / bpm_now)
    beats = np.asarray(beat_times, dtype=np.float64)
    pitches = [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60, 62, 64, 65, 67, 69]
    notes: list[NoteEvent] = []
    for index in range(len(beats) - 1):
        note_start = float(beats[index])
        next_beat = float(beats[index + 1])
        pitch = pitches[index % len(pitches)]
        # Eighth notes make the tempo change observable while staying legible.
        for sub in range(2):
            sub_start = note_start + (next_beat - note_start) * sub / 2.0
            sub_end = note_start + (next_beat - note_start) * (sub + 1) / 2.0
            notes.append(
                _note(
                    pitch if sub == 0 else pitch + 2,
                    sub_start,
                    sub_end - 0.015,
                    velocity=94 if sub == 0 else 72,
                )
            )
    end_time = float(beats[-1]) + 0.22
    audio = render_notes(notes, end_time, default_instrument="piano", seed=8)
    return SyntheticCase(
        name="tempo_ramp",
        title="速度变化（渐快）",
        description="约 8 秒内从 90 BPM 连续加速到约 140 BPM 的八分音符旋律。",
        audio=audio,
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=beats,
        duration_s=end_time,
        metadata={
            "ground_truth": "synthetic_additive",
            "expected_voice_count": 1,
            "expected_bpm_start": 90.0,
            "expected_bpm_end": 140.0,
        },
    )


def _reverb_sustain() -> SyntheticCase:
    bpm, start = 88.0, 0.25
    period = 60.0 / bpm
    chords = [
        [48, 60, 64, 67],
        [43, 59, 62, 67],
        [45, 60, 64, 69],
        [41, 60, 65, 69],
    ]
    notes: list[NoteEvent] = []
    for chord_index, chord in enumerate(chords):
        chord_start = start + chord_index * 2.0 * period
        for pitch in chord:
            notes.append(
                _note(
                    pitch,
                    chord_start,
                    chord_start + 2.0 * period * 0.92,
                    velocity=82 if pitch < 50 else 78,
                )
            )
        # A quiet octave-higher echo later in the chord creates a real doubling.
        if chord_index in (1, 3):
            notes.append(
                _note(
                    chord[-1] + 12,
                    chord_start + period,
                    chord_start + 1.8 * period,
                    velocity=54,
                )
            )
    end_time = max(note.end for note in notes) + 1.15
    beats = _beats_constant(start, bpm, end_time)
    audio = render_notes(
        notes,
        end_time,
        default_instrument="piano",
        reverb=True,
        noise_snr_db=38.0,
        seed=9,
    )
    return SyntheticCase(
        name="reverb_sustain",
        title="长延音与混响",
        description="88 BPM，长和弦、真实八度叠加、1 秒混响尾音与低电平噪声。",
        audio=audio,
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=beats,
        duration_s=end_time,
        metadata={"ground_truth": "synthetic_additive", "expected_voice_count": 4},
    )


def _mixed_instruments() -> SyntheticCase:
    bpm, start = 116.0, 0.2
    period = 60.0 / bpm
    notes: list[NoteEvent] = []
    melody = [72, 74, 76, 79, 81, 79, 76, 74, 72, 76, 79, 81, 79, 76, 74, 72]
    for index, pitch in enumerate(melody):
        notes.append(
            _note(
                pitch,
                start + index * period / 2,
                start + index * period / 2 + period / 2 * 0.82,
                voice=0,
                velocity=86,
            )
        )
    guitar_pattern = [48, 55, 52, 59, 55, 52, 48, 55, 53, 60, 57, 65, 60, 57, 53, 60]
    for index, pitch in enumerate(guitar_pattern):
        notes.append(
            _note(
                pitch,
                start + index * period / 2,
                start + index * period / 2 + period / 2 * 0.72,
                voice=1,
                velocity=74,
            )
        )
    bass_pitches = [36, 43, 45, 41]
    for index, pitch in enumerate(bass_pitches):
        notes.append(
            _note(
                pitch,
                start + index * period * 2,
                start + index * period * 2 + period * 1.85,
                voice=2,
                velocity=94,
            )
        )
    end_time = max(note.end for note in notes) + 0.28
    beats = _beats_constant(start, bpm, end_time)
    audio = render_notes(
        notes,
        end_time,
        instrument_by_voice={0: "flute", 1: "guitar", 2: "bass"},
        seed=10,
    )
    return SyntheticCase(
        name="mixed_instruments",
        title="不同乐器混合",
        description="116 BPM，长笛旋律、拨弦分解和弦与低音提琴式低音，共 16 个八分音符。",
        audio=audio,
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=beats,
        duration_s=end_time,
        metadata={"ground_truth": "synthetic_additive", "expected_voice_count": 3},
    )


def _pickup_melody() -> SyntheticCase:
    bpm = 100.0
    period = 60.0 / bpm
    downbeat = 0.5
    notes = [
        _note(67, downbeat - period * 0.5, downbeat - 0.03),
        _note(69, downbeat, downbeat + period - 0.03),
        _note(71, downbeat + period, downbeat + 2 * period - 0.03),
        _note(72, downbeat + 2 * period, downbeat + 3 * period - 0.03),
        _note(74, downbeat + 3 * period, downbeat + 4 * period - 0.03),
        _note(72, downbeat + 4 * period, downbeat + 5 * period - 0.03),
    ]
    end_time = max(note.end for note in notes) + 0.25
    beats = _beats_constant(downbeat, bpm, end_time)
    audio = render_notes(notes, end_time, default_instrument="piano", seed=11)
    return SyntheticCase(
        name="pickup_melody",
        title="弱起",
        description="100 BPM，强拍前 0.5 拍弱起，随后四拍旋律。",
        audio=audio,
        sample_rate=DEFAULT_SR,
        notes=notes,
        beat_times=beats,
        duration_s=end_time,
        metadata={"ground_truth": "synthetic_additive", "expected_voice_count": 1},
    )


BUILDERS = {
    "single_melody": _single_melody,
    "piano_chords": _piano_chords,
    "bass_with_chords": _bass_with_chords,
    "polyphonic_counterpoint": _polyphonic_counterpoint,
    "fast_notes": _fast_notes,
    "syncopation": _syncopation,
    "triplets": _triplets,
    "tempo_ramp": _tempo_ramp,
    "reverb_sustain": _reverb_sustain,
    "mixed_instruments": _mixed_instruments,
    "pickup_melody": _pickup_melody,
}


def build_case(name: str) -> SyntheticCase:
    if name not in BUILDERS:
        raise KeyError(f"unknown synthetic case: {name!r}")
    return BUILDERS[name]()


def build_synthetic_suite(names: Iterable[str] | None = None) -> list[SyntheticCase]:
    selected = list(names) if names is not None else list(BUILDERS)
    return [build_case(name) for name in selected]
