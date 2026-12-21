from __future__ import annotations

import mido
import pytest

from transcription_engine.midi_io import read_midi_file, read_midi_notes


def _write_midi(path, tracks, *, ticks_per_beat=480):
    midi = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
    for messages in tracks:
        track = mido.MidiTrack()
        for delta, message in messages:
            track.append(message.copy(time=delta))
        midi.tracks.append(track)
    midi.save(str(path))
    return path


def test_read_midi_notes_handles_tempo_map_channels_and_pedal(tmp_path):
    conductor = [
        (0, mido.MetaMessage("set_tempo", tempo=500_000)),
        (480, mido.MetaMessage("set_tempo", tempo=250_000)),
        (480, mido.MetaMessage("end_of_track")),
    ]
    player = [
        (0, mido.Message("note_on", channel=0, note=60, velocity=80)),
        (0, mido.Message("control_change", channel=0, control=64, value=127)),
        (240, mido.Message("note_off", channel=0, note=60, velocity=0)),
        (240, mido.Message("note_on", channel=1, note=64, velocity=90)),
        (240, mido.Message("control_change", channel=0, control=64, value=0)),
        (240, mido.Message("note_off", channel=1, note=64, velocity=0)),
        (0, mido.MetaMessage("end_of_track")),
    ]
    path = _write_midi(tmp_path / "tempo.mid", [conductor, player])
    result = read_midi_file(path)
    assert result.ticks_per_beat == 480
    assert result.unresolved_note_ons == 0
    assert result.track_count == 2
    assert len(result.notes) == 2
    first, second = result.notes
    assert (first.pitch, first.voice, first.velocity) == (60, 0, 80)
    assert first.start == pytest.approx(0.0, abs=1e-9)
    assert first.end == pytest.approx(0.25, abs=1e-9)
    # Second note begins after the tempo change to 250,000 us per beat.
    assert (second.pitch, second.voice, second.velocity) == (64, 1, 90)
    assert second.start == pytest.approx(0.5, abs=1e-9)
    assert second.end == pytest.approx(0.75, abs=1e-9)
    assert [event["tempo_us"] for event in result.tempo_events] == [500_000, 250_000]
    assert [(event["time_s"], event["value"]) for event in result.pedal_events] == [
        (0.0, 127),
        (0.625, 0),
    ]
    assert read_midi_notes(path)[0].source == path.name


def test_read_midi_pairs_repeated_overlapping_notes_fifo(tmp_path):
    player = [
        (0, mido.Message("note_on", channel=0, note=60, velocity=70)),
        (96, mido.Message("note_on", channel=0, note=60, velocity=90)),
        (96, mido.Message("note_off", channel=0, note=60, velocity=0)),
        (192, mido.Message("note_off", channel=0, note=60, velocity=0)),
        (0, mido.Message("note_on", channel=0, note=72, velocity=60)),  # unclosed
        (0, mido.MetaMessage("end_of_track")),
    ]
    path = _write_midi(tmp_path / "repeat.mid", [[(0, mido.MetaMessage("end_of_track"))], player])
    result = read_midi_file(path)
    assert result.unresolved_note_ons == 1
    assert len(result.notes) == 2
    ordered = sorted(result.notes, key=lambda note: note.start)
    assert ordered[0].velocity == 70
    assert ordered[1].velocity == 90
    assert ordered[0].start == pytest.approx(0.0, abs=1e-9)
    assert ordered[0].end == pytest.approx(0.2, abs=1e-9)
    assert ordered[1].start == pytest.approx(0.1, abs=1e-9)
    assert ordered[1].end == pytest.approx(0.4, abs=1e-9)
