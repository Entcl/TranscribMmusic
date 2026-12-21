from __future__ import annotations

import mido
import numpy as np
import pytest
import soundfile as sf

from transcription_engine.ab_compare import render_midi_to_wav
from transcription_engine.midi_io import (
    apply_sustain_pedal,
    read_midi_file,
    read_midi_notes,
)
from transcription_engine.models import NoteEvent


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


def test_apply_sustain_pedal_is_channel_aware_and_stops_at_pedal_up():
    notes = [
        NoteEvent(60, 0.0, 0.5, voice=0),
        NoteEvent(64, 0.0, 0.5, voice=1),
        NoteEvent(67, 0.2, 1.0, voice=0),
        NoteEvent(72, 0.6, 1.2, voice=0),
    ]
    pedal_events = [
        {"time_s": 0.2, "value": 127, "channel": 0, "track": 0},
        {"time_s": 1.0, "value": 0, "channel": 0, "track": 0},
    ]
    sounding = apply_sustain_pedal(notes, pedal_events)
    assert sounding[0].end == pytest.approx(1.0)
    assert sounding[1].end == pytest.approx(0.5)  # channel 1 is not pedalled
    assert sounding[2].end == pytest.approx(1.0)  # ends at pedal-up: unchanged
    assert sounding[3].end == pytest.approx(1.2)  # starts after the pedal interval
    # A later file end must not change already matched down/up pairs.
    assert apply_sustain_pedal(notes, pedal_events, end_time_s=5.0) == sounding


def test_file_end_does_not_change_already_resolved_pedal_events():
    notes = [NoteEvent(60, 0.0, 0.1, voice=0)]
    pedal_events = [
        {"time_s": 0.0, "value": 127, "channel": 0, "track": 0},
        {"time_s": 0.4, "value": 0, "channel": 0, "track": 0},
    ]
    without_end = apply_sustain_pedal(notes, pedal_events)
    with_end = apply_sustain_pedal(notes, pedal_events, end_time_s=10.0)
    assert without_end[0].end == pytest.approx(0.4)
    assert with_end == without_end


def test_unclosed_cc64_pedal_extends_to_midi_file_end(tmp_path):
    player = [
        (0, mido.Message("note_on", channel=0, note=60, velocity=90)),
        (0, mido.Message("control_change", channel=0, control=64, value=127)),
        (96, mido.Message("note_off", channel=0, note=60, velocity=0)),
        (864, mido.MetaMessage("end_of_track")),
    ]
    path = _write_midi(
        tmp_path / "open_pedal.mid",
        [[(0, mido.MetaMessage("end_of_track"))], player],
    )
    parsed = read_midi_file(path)
    assert parsed.notes[0].end == pytest.approx(0.1)
    assert parsed.duration_s == pytest.approx(1.0)
    assert len(parsed.pedal_events) == 1
    assert parsed.pedal_events[0]["track_end_s"] == pytest.approx(1.0)

    sounding = apply_sustain_pedal(
        parsed.notes, parsed.pedal_events, end_time_s=parsed.duration_s
    )
    assert sounding[0].end == pytest.approx(1.0)
    assert parsed.notes[0].end == pytest.approx(0.1)
    # The per-track end retained by read_midi_file is also a valid default.
    assert apply_sustain_pedal(parsed.notes, parsed.pedal_events)[0].end == pytest.approx(
        1.0
    )


def test_open_pedal_does_not_extend_notes_on_other_channels():
    notes = [
        NoteEvent(60, 0.0, 0.1, voice=0),
        NoteEvent(64, 0.0, 0.1, voice=1),
    ]
    pedal_events = [{"time_s": 0.0, "value": 127, "channel": 0, "track": 0}]
    sounding = apply_sustain_pedal(notes, pedal_events, end_time_s=1.0)
    assert sounding[0].end == pytest.approx(1.0)
    assert sounding[1].end == pytest.approx(0.1)


def test_open_pedal_without_reliable_end_uses_same_channel_known_horizon():
    notes = [
        NoteEvent(60, 0.0, 0.1, voice=0),
        NoteEvent(62, 0.2, 0.6, voice=0),
        NoteEvent(64, 0.0, 0.9, voice=1),
    ]
    pedal_events = [{"time_s": 0.0, "value": 127, "channel": 0, "track": 0}]
    sounding = apply_sustain_pedal(notes, pedal_events)
    assert [note.end for note in sounding] == pytest.approx([0.6, 0.6, 0.9])
    invalid_end = apply_sustain_pedal(
        notes, pedal_events, end_time_s=float("nan")
    )
    assert [note.end for note in invalid_end] == pytest.approx([0.6, 0.6, 0.9])


def test_render_midi_to_wav_holds_notes_until_cc64_pedal_up(tmp_path):
    def _write(path, *, pedal: bool):
        messages = [
            (0, mido.Message("note_on", channel=0, note=60, velocity=90)),
        ]
        if pedal:
            messages.append(
                (0, mido.Message("control_change", channel=0, control=64, value=127))
            )
        messages.append((96, mido.Message("note_off", channel=0, note=60, velocity=0)))
        if pedal:
            messages.append(
                (864, mido.Message("control_change", channel=0, control=64, value=0))
            )
        messages.append((0, mido.MetaMessage("end_of_track")))
        return _write_midi(path, [[(0, mido.MetaMessage("end_of_track"))], messages])

    dry_midi = _write(tmp_path / "dry.mid", pedal=False)
    pedal_midi = _write(tmp_path / "pedal.mid", pedal=True)
    dry = render_midi_to_wav(
        dry_midi, tmp_path / "dry.wav", duration_s=1.2, sample_rate=22050
    )
    wet = render_midi_to_wav(
        pedal_midi, tmp_path / "wet.wav", duration_s=1.2, sample_rate=22050
    )
    assert dry["sustained_note_count"] == 0
    assert dry["pedal_event_count"] == 0
    assert wet["sustained_note_count"] == 1
    assert wet["pedal_event_count"] == 2
    assert wet["wav_sha256"] != dry["wav_sha256"]
    dry_audio, _ = sf.read(tmp_path / "dry.wav", dtype="float32")
    wet_audio, _ = sf.read(tmp_path / "wet.wav", dtype="float32")
    start, end = int(0.3 * 22050), int(0.85 * 22050)
    dry_rms = float(np.sqrt(np.mean(dry_audio[start:end] ** 2)))
    wet_rms = float(np.sqrt(np.mean(wet_audio[start:end] ** 2)))
    assert dry_rms == pytest.approx(0.0, abs=1e-6)
    assert wet_rms > 0.01


def test_render_midi_to_wav_holds_unclosed_cc64_until_file_end(tmp_path):
    messages = [
        (0, mido.Message("note_on", channel=0, note=60, velocity=90)),
        (0, mido.Message("control_change", channel=0, control=64, value=127)),
        (96, mido.Message("note_off", channel=0, note=60, velocity=0)),
        (864, mido.MetaMessage("end_of_track")),
    ]
    path = _write_midi(
        tmp_path / "render_open_pedal.mid",
        [[(0, mido.MetaMessage("end_of_track"))], messages],
    )
    rendered = render_midi_to_wav(
        path, tmp_path / "render_open_pedal.wav", duration_s=1.2, sample_rate=22050
    )
    assert rendered["sustained_note_count"] == 1
    assert rendered["pedal_event_count"] == 1
    audio, _ = sf.read(tmp_path / "render_open_pedal.wav", dtype="float32")
    start, end = int(0.3 * 22050), int(0.85 * 22050)
    assert float(np.sqrt(np.mean(audio[start:end] ** 2))) > 0.01


def test_read_midi_rejects_type_2_timeline_merging(tmp_path):
    midi = mido.MidiFile(type=2, ticks_per_beat=480)
    for pitch in (60, 64):
        track = mido.MidiTrack()
        track.append(mido.Message("note_on", channel=0, note=pitch, velocity=80, time=0))
        track.append(mido.Message("note_off", channel=0, note=pitch, velocity=0, time=120))
        midi.tracks.append(track)
    path = tmp_path / "type2.mid"
    midi.save(str(path))
    with pytest.raises(ValueError, match="MIDI type 2"):
        read_midi_file(path)
