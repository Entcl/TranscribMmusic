from __future__ import annotations

import numpy as np
import pytest

from transcription_engine import CleanupMode, TranscriptionConfig
from transcription_engine.errors import ConfigError
from transcription_engine.models import NoteEvent
from transcription_engine.note_cleanup import cleanup_notes


def _times(duration=2.5, step=0.01):
    return np.arange(0.0, duration, step, dtype=np.float64)


def _grid(duration=2.5, step=0.01):
    times = _times(duration, step)
    energy = np.zeros((len(times), 88), dtype=np.float32)
    onset_act = np.zeros((len(times), 88), dtype=np.float32)
    return times, energy, onset_act


def _fill(values, times, pitch, start, end, level):
    mask = (times >= start) & (times < end)
    values[mask, pitch - 21] = level


def _onset_peak(activations, times, pitch, at, level):
    index = int(np.argmin(np.abs(times - at)))
    activations[max(0, index - 1) : index + 2, pitch - 21] = level


def test_cleanup_mode_defaults_and_config_validation():
    config = TranscriptionConfig()
    assert config.cleanup_mode is CleanupMode.LIGHT
    assert config.to_dict()["cleanup_mode"] == "light"
    assert TranscriptionConfig.from_mapping(config.to_dict()) == config
    assert TranscriptionConfig(cleanup_mode="off").cleanup_mode is CleanupMode.OFF
    assert TranscriptionConfig(cleanup_mode="medium").cleanup_mode is CleanupMode.MEDIUM
    with pytest.raises(ConfigError):
        TranscriptionConfig(cleanup_mode="strong")


def test_cleanup_off_is_a_true_noop_and_preserves_notes():
    times, energy, onset_act = _grid()
    notes = [NoteEvent(60, 1.0, 1.06, confidence=0.51, onset_strength=0.1, flags=("frame_only",))]
    result = cleanup_notes(
        notes,
        config=TranscriptionConfig(cleanup_mode=CleanupMode.OFF),
        fundamental_energy=energy,
        energy_times=times,
        pitch_onset_activations=onset_act,
        pitch_times=times,
    )
    assert result.notes == notes
    assert result.report.applied is False
    assert result.report.before_count == 1
    assert result.report.after_count == 1
    assert result.report.removed_count == 0
    assert result.report.filtered_notes == []


def test_light_removes_short_weak_note_and_reports_required_fields():
    times, energy, onset_act = _grid()
    # Background note level makes the candidate's CQT fundamental weak, while
    # its energy stays flat (no attack rise).
    _fill(energy, times, 48, 0.0, 2.5, 1.0)
    _fill(energy, times, 60, 0.5, 1.5, 0.05)
    note = NoteEvent(60, 1.0, 1.06, confidence=0.52, onset_strength=0.20)
    result = cleanup_notes(
        [note],
        config=TranscriptionConfig(cleanup_mode=CleanupMode.LIGHT),
        fundamental_energy=energy,
        energy_times=times,
        pitch_onset_activations=onset_act,
        pitch_times=times,
    )
    report = result.report
    assert report.applied is True
    assert report.before_count == 1
    assert report.after_count == 0
    assert report.removed_count == 1
    assert result.notes == []
    assert report.filtered_notes
    item = report.filtered_notes[0]
    for key in ("pitch", "start", "end", "confidence", "reason", "codes"):
        assert key in item
    assert item["pitch"] == 60
    assert item["start"] == pytest.approx(1.0)
    assert item["end"] == pytest.approx(1.06)
    assert item["confidence"] == pytest.approx(0.52)
    assert "suspect_" in " ".join(item["codes"])
    assert item["reason"]
    # The original NoteEvent object is never mutated.
    assert note.flags == ()


def test_light_marks_but_keeps_long_low_confidence_weak_attack_note_with_cqt_support():
    times, energy, onset_act = _grid()
    _fill(energy, times, 72, 0.5, 2.1, 1.0)  # strong sustained CQT fundamental
    note = NoteEvent(
        72, 0.5, 2.1, confidence=0.52, onset_strength=0.15, flags=("frame_only",)
    )
    result = cleanup_notes(
        [note],
        config=TranscriptionConfig(cleanup_mode=CleanupMode.LIGHT),
        fundamental_energy=energy,
        energy_times=times,
        pitch_onset_activations=onset_act,
        pitch_times=times,
    )
    assert len(result.notes) == 1
    assert result.report.removed_count == 0
    assert result.notes[0].start == note.start and result.notes[0].end == note.end
    assert "suspect_low_confidence_isolated" in result.notes[0].flags
    assert "suspect_low_confidence_isolated" not in note.flags
    assert result.report.marked_notes
    assert result.report.marked_notes[0]["removed"] is False


def test_cleanup_preserves_real_fast_notes_and_ornaments_with_clear_attack():
    times, energy, onset_act = _grid()
    _fill(energy, times, 48, 0.0, 2.5, 1.0)
    # Fast real note (~90 ms) and short ornament (~50 ms), both with clear
    # pitch-specific onset activation; the ornament is intentionally weak in CQT.
    _fill(energy, times, 72, 0.3, 0.39, 0.9)
    _fill(energy, times, 74, 1.0, 1.05, 0.05)
    _onset_peak(onset_act, times, 72, 0.30, 0.92)
    _onset_peak(onset_act, times, 74, 1.00, 0.88)
    fast = NoteEvent(72, 0.30, 0.39, confidence=0.85, onset_strength=0.95)
    ornament = NoteEvent(74, 1.00, 1.05, confidence=0.65, onset_strength=0.90)
    for mode in (CleanupMode.LIGHT, CleanupMode.MEDIUM):
        result = cleanup_notes(
            [fast, ornament],
            config=TranscriptionConfig(cleanup_mode=mode),
            fundamental_energy=energy,
            energy_times=times,
            pitch_onset_activations=onset_act,
            pitch_times=times,
        )
        assert [item.pitch for item in result.notes] == [72, 74]
        assert result.report.removed_count == 0
        assert all(
            a.start == b.start and a.end == b.end and a.pitch == b.pitch
            for a, b in zip(result.notes, [fast, ornament])
        )


def test_overtone_without_fundamental_support_is_removed_but_real_octave_kept():
    times, energy, onset_act = _grid()
    _fill(energy, times, 48, 0.4, 1.6, 1.0)
    # Ghost octave: weak CQT energy, short, near-threshold confidence.
    _fill(energy, times, 60, 0.4, 1.6, 0.06)
    lower = NoteEvent(48, 0.4, 1.6, confidence=0.9, onset_strength=0.95)
    ghost = NoteEvent(
        60, 0.4, 0.46, confidence=0.52, onset_strength=0.50,
        flags=("possible_overtone_kept",),
    )
    result = cleanup_notes(
        [lower, ghost],
        config=TranscriptionConfig(cleanup_mode=CleanupMode.LIGHT),
        fundamental_energy=energy,
        energy_times=times,
        pitch_onset_activations=onset_act,
        pitch_times=times,
    )
    assert [item.pitch for item in result.notes] == [48]
    assert "suspect_overtone_weak_fundamental" in result.report.filtered_notes[0]["codes"]

    # A real simultaneous octave has strong CQT support and must be kept even
    # at medium strength.
    times2, energy2, onset2 = _grid()
    _fill(energy2, times2, 48, 0.4, 1.6, 1.0)
    _fill(energy2, times2, 60, 0.4, 1.3, 0.8)
    _onset_peak(onset2, times2, 60, 0.4, 0.9)
    real_octave = NoteEvent(60, 0.4, 1.3, confidence=0.90, onset_strength=0.95)
    for mode in (CleanupMode.LIGHT, CleanupMode.MEDIUM):
        kept = cleanup_notes(
            [NoteEvent(48, 0.4, 1.6, confidence=0.9, onset_strength=0.95), real_octave],
            config=TranscriptionConfig(cleanup_mode=mode),
            fundamental_energy=energy2,
            energy_times=times2,
            pitch_onset_activations=onset2,
            pitch_times=times2,
        )
        assert {note.pitch for note in kept.notes} == {48, 60}
        assert kept.report.removed_count == 0


def test_independent_fundamental_rise_protects_real_reattack_octave():
    times, energy, onset_act = _grid()
    _fill(energy, times, 48, 0.1, 1.8, 1.0)
    # Candidate starts later and its own fundamental energy rises sharply.
    _fill(energy, times, 60, 0.1, 0.8, 0.02)
    _fill(energy, times, 60, 0.8, 1.4, 0.5)
    lower = NoteEvent(48, 0.1, 1.8, confidence=0.9, onset_strength=0.95)
    reattack = NoteEvent(60, 0.8, 1.4, confidence=0.55, onset_strength=0.30)
    result = cleanup_notes(
        [lower, reattack],
        config=TranscriptionConfig(cleanup_mode=CleanupMode.MEDIUM),
        fundamental_energy=energy,
        energy_times=times,
        pitch_onset_activations=onset_act,
        pitch_times=times,
    )
    assert 60 in {note.pitch for note in result.notes}
    assert all(
        "suspect_overtone_weak_fundamental" not in item["codes"]
        for item in result.report.filtered_notes
    )


def test_continuity_outlier_without_audio_evidence_is_removed_and_flagged():
    times, energy, onset_act = _grid()
    _fill(energy, times, 48, 0.0, 2.5, 1.0)
    _fill(energy, times, 84, 0.15, 0.45, 0.05)
    voice_notes = [
        NoteEvent(60, 0.0, 0.2, confidence=0.9, onset_strength=0.95, voice=0),
        NoteEvent(84, 0.3, 0.35, confidence=0.52, onset_strength=0.20, voice=0),
        NoteEvent(62, 0.5, 0.7, confidence=0.9, onset_strength=0.95, voice=0),
    ]
    result = cleanup_notes(
        voice_notes,
        config=TranscriptionConfig(cleanup_mode=CleanupMode.LIGHT),
        fundamental_energy=energy,
        energy_times=times,
        pitch_onset_activations=onset_act,
        pitch_times=times,
    )
    assert 84 not in {note.pitch for note in result.notes}
    removed = next(item for item in result.report.filtered_notes if item["pitch"] == 84)
    assert "suspect_continuity_gap" in removed["codes"]
    assert removed["reason"]

    # Same voice jump with strong audio evidence must be preserved.
    times2, energy2, onset2 = _grid()
    _fill(energy2, times2, 84, 0.25, 0.4, 0.9)
    _onset_peak(onset2, times2, 84, 0.3, 0.9)
    strong = [
        NoteEvent(60, 0.0, 0.2, confidence=0.9, onset_strength=0.95, voice=0),
        NoteEvent(84, 0.3, 0.35, confidence=0.88, onset_strength=0.95, voice=0),
        NoteEvent(62, 0.5, 0.7, confidence=0.9, onset_strength=0.95, voice=0),
    ]
    kept = cleanup_notes(
        strong,
        config=TranscriptionConfig(cleanup_mode=CleanupMode.MEDIUM),
        fundamental_energy=energy2,
        energy_times=times2,
        pitch_onset_activations=onset2,
        pitch_times=times2,
    )
    assert 84 in {note.pitch for note in kept.notes}
    kept_note = next(note for note in kept.notes if note.pitch == 84)
    assert "suspect_continuity_gap" not in kept_note.flags


@pytest.mark.parametrize("mode", [CleanupMode.LIGHT, CleanupMode.MEDIUM])
@pytest.mark.parametrize(
    "evidence_kind",
    [
        "none",
        "energy_only",
        "pitch_onset_only",
        "wrong_shape",
        "non_finite",
    ],
)
def test_insufficient_audio_evidence_keeps_notes_and_marks_suspect(mode, evidence_kind):
    """Safety gate: no removal without both valid CQT and pitch-onset grids."""

    times, energy, onset_act = _grid()
    _fill(energy, times, 48, 0.0, 2.5, 1.0)
    _fill(energy, times, 60, 0.5, 1.5, 0.05)
    note = NoteEvent(
        60,
        1.0,
        1.06,
        confidence=0.52,
        onset_strength=0.20,
        flags=("frame_only",),
    )
    kwargs = {}
    if evidence_kind == "energy_only":
        kwargs = {
            "fundamental_energy": energy,
            "energy_times": times,
        }
    elif evidence_kind == "pitch_onset_only":
        kwargs = {
            "pitch_onset_activations": onset_act,
            "pitch_times": times,
        }
    elif evidence_kind == "wrong_shape":
        kwargs = {
            "fundamental_energy": energy[:, :87],
            "energy_times": times,
            "pitch_onset_activations": onset_act,
            "pitch_times": times,
        }
    elif evidence_kind == "non_finite":
        bad = energy.copy()
        bad[0, 0] = np.nan
        kwargs = {
            "fundamental_energy": bad,
            "energy_times": times,
            "pitch_onset_activations": onset_act,
            "pitch_times": times,
        }
    result = cleanup_notes(
        [note],
        config=TranscriptionConfig(cleanup_mode=mode),
        **kwargs,
    )
    report = result.report
    assert report.applied is True
    assert report.filtered_notes == []
    assert report.removed_count == 0
    assert report.before_count == 1
    assert report.after_count == 1
    assert report.suspect_marked_count == 1
    assert len(result.notes) == 1
    kept = result.notes[0]
    assert kept is not note
    assert (kept.pitch, kept.start, kept.end) == (note.pitch, note.start, note.end)
    assert any(flag.startswith("suspect_") for flag in kept.flags)
    assert note.flags == ("frame_only",)  # original object is untouched
    assert report.marked_notes and report.marked_notes[0]["removed"] is False


@pytest.mark.parametrize("mode", [CleanupMode.LIGHT, CleanupMode.MEDIUM])
def test_valid_audio_evidence_still_runs_phase2_rules(mode):
    """The fail-closed gate must not block the existing rules on valid evidence."""

    times, energy, onset_act = _grid()
    _fill(energy, times, 48, 0.0, 2.5, 1.0)
    _fill(energy, times, 60, 0.5, 1.5, 0.05)
    note = NoteEvent(60, 1.0, 1.06, confidence=0.52, onset_strength=0.20)
    result = cleanup_notes(
        [note],
        config=TranscriptionConfig(cleanup_mode=mode),
        fundamental_energy=energy,
        energy_times=times,
        pitch_onset_activations=onset_act,
        pitch_times=times,
    )
    assert result.report.removed_count == 1
    assert result.notes == []
    assert result.report.filtered_notes[0]["removed"] is True
