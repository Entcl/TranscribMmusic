from __future__ import annotations

import numpy as np
import pytest

from transcription_engine import (
    QuantizationMode,
    RhythmGrid,
    TranscriptionConfig,
)
from transcription_engine.models import BeatGrid, NoteEvent
from transcription_engine.quantization import (
    beat_position_to_seconds,
    choose_auto_grid,
    quantize_notes,
    seconds_to_beat_position,
)


def _grid(bpm=120.0, duration=8.0, start=0.0):
    times = np.arange(start, duration + 1e-9, 60.0 / bpm)
    return BeatGrid(bpm, times, steady=True, source="test")


def _notes_at_fraction(fraction: float, bpm: float = 120.0, beats: int = 8) -> list[NoteEvent]:
    period = 60.0 / bpm
    return [
        NoteEvent(60, index * period + fraction * period, (index + 1) * period - 0.03)
        for index in range(beats)
    ]


def test_seconds_and_beat_position_roundtrip_with_tempo_change():
    beats = np.array([0.0, 0.4, 0.9, 1.5, 2.3])
    for seconds in [0.0, 0.2, 0.4, 0.7, 1.2, 2.3]:
        position = seconds_to_beat_position(seconds, beats)
        assert beat_position_to_seconds(position, beats) == pytest.approx(seconds, abs=1e-9)


@pytest.mark.parametrize(
    "fraction, expected_subdivision",
    [(0.0, 1), (0.5, 2), (0.25, 4), (1.0 / 3.0, 3)],
)
def test_auto_grid_recognises_straight_and_triplet_subdivisions(
    fraction, expected_subdivision
):
    grid = _grid()
    notes = _notes_at_fraction(fraction) if fraction else _notes_at_fraction(0.0)
    chosen, scores, _reason = choose_auto_grid(notes, grid)
    assert chosen == expected_subdivision
    assert scores


def test_quantization_is_optional_and_never_mutates_raw_notes():
    grid = _grid()
    notes = [NoteEvent(60, 0.52, 1.08), NoteEvent(64, 1.05, 1.28)]
    original = [(note.start, note.end) for note in notes]
    config = TranscriptionConfig(
        quantization=QuantizationMode.MEDIUM, rhythm_grid=RhythmGrid.EIGHTH
    )
    result = quantize_notes(notes, grid, config, duration_s=8.0)
    assert result is not None
    assert result.report.applied is True
    assert result.report.resolved_grid == "eighth"
    assert result.report.subdivisions_per_beat == 2
    assert result.report.mean_abs_start_shift_ms > 0
    assert [(note.start, note.end) for note in notes] == original
    assert all("quantized" in note.flags for note in result.notes)
    assert notes[0].start == 0.52
    assert result.notes[0].start == pytest.approx(0.5, abs=0.02)
    assert result.notes[0].end == pytest.approx(1.0, abs=0.06)


def test_strong_quantization_lands_on_grid_and_light_moves_less():
    grid = _grid()
    notes = [NoteEvent(60, 0.26, 0.74)]
    values = {}
    for mode in (QuantizationMode.LIGHT, QuantizationMode.STRONG):
        cfg = TranscriptionConfig(
            quantization=mode, rhythm_grid=RhythmGrid.EIGHTH
        )
        result = quantize_notes(notes, grid, cfg)
        assert result is not None
        values[mode] = abs(result.notes[0].start - 0.25)
    assert values[QuantizationMode.STRONG] < values[QuantizationMode.LIGHT] < 0.01
    strong = quantize_notes(
        notes,
        grid,
        TranscriptionConfig(
            quantization=QuantizationMode.STRONG, rhythm_grid=RhythmGrid.EIGHTH
        ),
    )
    assert strong is not None
    assert strong.notes[0].start == pytest.approx(0.25, abs=1e-9)
    assert strong.notes[0].end == pytest.approx(0.75, abs=1e-9)


def test_off_mode_and_missing_beat_grid_do_not_quantize():
    notes = [NoteEvent(60, 0.11, 0.31)]
    off = quantize_notes(
        notes,
        _grid(),
        TranscriptionConfig(quantization=QuantizationMode.OFF),
    )
    assert off is None
    missing = quantize_notes(
        notes,
        None,
        TranscriptionConfig(
            quantization=QuantizationMode.STRONG, rhythm_grid=RhythmGrid.EIGHTH
        ),
    )
    assert missing is not None
    assert missing.report.applied is False
    assert missing.notes[0].start == notes[0].start
    assert missing.notes[0].end == notes[0].end
    assert "quantization_skipped" in missing.notes[0].flags


def test_very_short_note_is_not_collapsed_by_quantization():
    grid = _grid(bpm=60.0)
    note = NoteEvent(60, 0.51, 0.53)
    result = quantize_notes(
        [note],
        grid,
        TranscriptionConfig(
            quantization=QuantizationMode.STRONG, rhythm_grid=RhythmGrid.QUARTER
        ),
        duration_s=8.0,
    )
    assert result is not None and result.report.applied
    assert result.notes[0].start == note.start
    assert result.notes[0].end == note.end
    assert "quantization_collapse_skipped" in result.notes[0].flags
    assert result.report.reason.find("保留原始时间") >= 0
