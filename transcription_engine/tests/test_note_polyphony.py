from __future__ import annotations

import numpy as np
import pytest

from transcription_engine.errors import NoteDetectionError
from transcription_engine.models import MIDI_PITCH_COUNT
from transcription_engine.note_detection import decode_note_events


def _blank_roll(frames=100, dt=0.01):
    return np.zeros((frames, 88), dtype=np.float32), np.zeros((frames, 88), dtype=np.float32), np.arange(frames) * dt


def test_decoder_outputs_all_simultaneous_pitches():
    notes, onsets, times = _blank_roll()
    for midi in (60, 64, 67):
        column = midi - 21
        notes[10:30, column] = 0.9
        onsets[10, column] = 0.95
    events = decode_note_events(
        notes,
        onsets,
        times,
        frame_threshold=0.5,
        onset_threshold=0.5,
        min_note_duration_s=0.05,
        allow_frame_only_notes=False,
    )
    assert {event.pitch for event in events} == {60, 64, 67}
    assert len(events) == 3
    assert all(event.start == pytest.approx(0.10) for event in events)
    assert all(event.end == pytest.approx(0.30, abs=0.012) for event in events)
    assert all(event.confidence >= 0.8 for event in events)
    assert all(event.voice == 0 for event in events)


def test_repeated_same_pitch_notes_are_not_collapsed():
    notes, onsets, times = _blank_roll(frames=100, dt=0.01)
    column = 60 - 21
    notes[10:25, column] = 0.85
    notes[50:70, column] = 0.9
    onsets[10, column] = 0.9
    onsets[50, column] = 0.95
    events = decode_note_events(
        notes,
        onsets,
        times,
        frame_threshold=0.5,
        min_note_duration_s=0.05,
        allow_frame_only_notes=False,
    )
    assert len(events) == 2
    assert [event.pitch for event in events] == [60, 60]
    assert events[0].start == pytest.approx(0.10)
    assert events[1].start == pytest.approx(0.50)
    assert events[0].end <= events[1].start


def test_frame_only_note_requires_activation_and_threshold_confidence():
    notes, onsets, times = _blank_roll()
    notes[10:30, 65 - 21] = 0.9
    notes[50:70, 67 - 21] = 0.52
    events = decode_note_events(
        notes,
        onsets,
        times,
        frame_threshold=0.5,
        allow_frame_only_notes=True,
    )
    assert len(events) == 1
    assert events[0].pitch == 65
    assert "frame_only" in events[0].flags
    # The 0.52 activation would have created a 0.322-confidence ghost before the
    # frame-only confidence gate was tightened.
    without_frame_only = decode_note_events(
        notes,
        onsets,
        times,
        frame_threshold=0.5,
        allow_frame_only_notes=False,
    )
    assert without_frame_only == []


def test_decoder_rejects_bad_activation_shapes():
    with pytest.raises(NoteDetectionError):
        decode_note_events(
            np.zeros((3, 87), dtype=np.float32),
            np.zeros((3, 87), dtype=np.float32),
            np.arange(3) * 0.01,
        )
    with pytest.raises(NoteDetectionError):
        decode_note_events(
            np.zeros((3, MIDI_PITCH_COUNT), dtype=np.float32),
            np.zeros((3, MIDI_PITCH_COUNT), dtype=np.float32),
            np.array([0.0, 0.0, 0.01]),
        )


def test_frame_only_region_reaching_the_final_frame_is_kept():
    frames, onsets, times = _blank_roll(frames=100, dt=0.01)
    frames[99, 65 - 21] = 0.9
    events = decode_note_events(
        frames,
        onsets,
        times,
        frame_threshold=0.5,
        min_note_duration_s=0.005,
        allow_frame_only_notes=True,
    )
    assert len(events) == 1
    assert events[0].pitch == 65
    assert events[0].start == pytest.approx(0.99)
    assert events[0].end == pytest.approx(1.0)


def test_same_pitch_overlap_cleanup_prefers_the_distinct_reattack():
    times = np.arange(100) * 0.01
    notes = np.zeros((100, 88), dtype=np.float32)
    onsets = np.zeros_like(notes)
    column = 60 - 21
    # One long activation with two distinct peaks: the second attack must trim
    # the first note rather than duplicate it.
    notes[5:60, column] = 0.85
    onsets[5, column] = 0.9
    onsets[35, column] = 0.92
    events = decode_note_events(
        notes, onsets, times, frame_threshold=0.5, min_note_duration_s=0.05, allow_frame_only_notes=False
    )
    assert len(events) == 2
    assert events[0].start == pytest.approx(0.05)
    assert events[1].start == pytest.approx(0.35)
    assert events[0].end == pytest.approx(events[1].start)


# Polyphonic DSP analysis is intentionally tested with a real CQT and not a
# mocked model.
def test_cqt_harmonic_nmf_supports_chords_and_keeps_multiple_activations():
    from transcription_engine.synthetic import build_case
    from transcription_engine.polyphonic_analysis import analyze_cqt_harmonic

    case = build_case("piano_chords")
    times, activation, onsets, fundamental = analyze_cqt_harmonic(
        case.audio, case.sample_rate, hop_length=256, iterations=32
    )
    assert activation.shape == (len(times), 88)
    assert np.isfinite(activation).all()
    assert activation.min() >= 0.0 and activation.max() <= 1.0
    active = activation[(times >= 0.28) & (times <= 0.55)].mean(axis=0)
    top = set(np.argsort(active)[-3:] + 21)
    assert top == {60, 64, 67}
    assert fundamental.shape == activation.shape
    assert onsets.shape == activation.shape


def test_fixed_dictionary_nmf_recovers_known_nonnegative_mixture():
    from transcription_engine.polyphonic_analysis import (
        build_harmonic_dictionary,
        fixed_dictionary_nmf,
    )

    dictionary = build_harmonic_dictionary()
    truth = np.zeros((88, 40), dtype=np.float32)
    for frame in range(10, 30):
        truth[0, frame] = 1.0
        truth[7, frame] = 0.7
        truth[12, frame] = 0.5
    spectrum = dictionary @ truth
    result = fixed_dictionary_nmf(spectrum, dictionary, iterations=40, block_frames=64)
    mean_activation = result[:, 10:30].mean(axis=1)
    assert int(np.argmax(mean_activation)) == 0
    assert mean_activation[7] > 0.3
    assert mean_activation[12] > 0.2
    assert float(result[:, :10].mean()) < 0.1


def test_overtone_filter_keeps_real_octave_and_removes_harmonic_ghosts():
    from transcription_engine.models import NoteEvent
    from transcription_engine.polyphonic_analysis import filter_overtone_notes

    times = np.arange(0, 2.0, 0.01)
    energy = np.zeros((len(times), 88), dtype=np.float32)
    low = NoteEvent(48, 0.2, 1.8)
    candidates = [
        NoteEvent(60, 0.2, 1.0),
        NoteEvent(67, 0.2, 1.0),
        NoteEvent(72, 0.2, 1.0),
        NoteEvent(76, 0.2, 1.0),
        NoteEvent(79, 0.2, 1.0),
    ]

    def fill(pitch, value):
        column = pitch - 21
        mask = (times >= 0.2) & (times < 1.8)
        energy[mask, column] = value

    fill(48, 1.0)
    fill(60, 0.7)  # plausible separate octave doubling
    fill(67, 0.2)  # 3rd harmonic ghost
    fill(72, 0.1)  # 4th harmonic ghost
    fill(76, 0.05)  # 5th harmonic ghost
    fill(79, 0.05)  # 6th harmonic ghost
    filtered, suspicions = filter_overtone_notes([low, *candidates], energy, times)
    kept = {note.pitch for note in filtered}
    assert kept == {48, 60}
    assert sum(item.removed for item in suspicions) == 4
    assert sum(item.harmonic_ratio == 3 for item in suspicions) >= 1


def test_mid_sustain_independent_attack_is_kept_when_fundamental_rises():
    from transcription_engine.models import NoteEvent
    from transcription_engine.polyphonic_analysis import filter_overtone_notes

    times = np.arange(0, 2.0, 0.01)
    energy = np.zeros((len(times), 88), dtype=np.float32)
    low = NoteEvent(48, 0.2, 1.9)
    energy[(times >= 0.2) & (times < 1.9), 48 - 21] = 1.0
    # Ghost third harmonic has no rise at its "onset".
    energy[(times >= 0.2) & (times < 1.9), 67 - 21] = 0.2
    # Real quiet octave note begins at 0.8 and raises the fundamental band.
    col = 60 - 21
    energy[(times >= 0.2) & (times < 0.8), col] = 0.05
    energy[(times >= 0.8) & (times < 1.5), col] = 0.3
    ghost = NoteEvent(67, 0.8, 1.2)
    real = NoteEvent(60, 0.8, 1.5)
    filtered, suspicions = filter_overtone_notes([low, ghost, real], energy, times)
    assert {note.pitch for note in filtered} == {48, 60}
    real_suspicion = [item for item in suspicions if item.candidate_pitch == 60][0]
    assert real_suspicion.independent_attack is True
    assert real_suspicion.removed is False
