from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
from itertools import product
import csv
import math
import xml.etree.ElementTree as ET
import zipfile

import pretty_midi

# Internally strings are ordered low to high: string 6 -> string 1.
TUNINGS = {
    "标准调弦 EADGBE": [40, 45, 50, 55, 59, 64],
    "降半音 EbAbDbGbBbEb": [39, 44, 49, 54, 58, 63],
    "Drop D DADGBE": [38, 45, 50, 55, 59, 64],
    "D 标准 DGCFAD": [38, 43, 48, 53, 57, 62],
}

@dataclass
class TabNote:
    pitch: int
    pitch_name: str
    start: float
    end: float
    velocity: int
    string: int  # Music notation string number: 1=high E, 6=low E
    fret: int
    track: int
    source_index: int


def _candidate_positions(pitch: int, tuning: list[int], max_fret: int):
    out = []
    for low_to_high_idx, open_pitch in enumerate(tuning):
        fret = pitch - open_pitch
        if 0 <= fret <= max_fret:
            string_no = 6 - low_to_high_idx
            out.append((string_no, fret, low_to_high_idx))
    return out


def _convert_pretty_midi(pm: pretty_midi.PrettyMIDI, tuning_name: str = "标准调弦 EADGBE",
                         max_fret: int = 22, max_hand_span: int = 5,
                         onset_tolerance: float = 0.045) -> dict:
    if tuning_name not in TUNINGS:
        raise ValueError(f"未知调弦：{tuning_name}")
    tuning = TUNINGS[tuning_name]
    raw = []
    for ti, inst in enumerate(pm.instruments):
        for ni, n in enumerate(inst.notes):
            raw.append({"pitch": int(n.pitch), "start": float(n.start), "end": float(n.end),
                        "velocity": int(n.velocity), "track": ti, "index": ni})
    raw.sort(key=lambda x: (x["start"], x["pitch"]))

    # Cluster near-simultaneous note attacks into chord events.
    groups = []
    for n in raw:
        if not groups or n["start"] - groups[-1]["anchor"] > onset_tolerance:
            groups.append({"anchor": n["start"], "notes": [n]})
        else:
            groups[-1]["notes"].append(n)

    assigned: list[TabNote] = []
    unplayable = []
    previous_center = 5.0
    previous_string_by_pitch = {}
    chord_warnings = []

    for gi, group in enumerate(groups):
        ns = group["notes"]
        candidate_lists = [_candidate_positions(n["pitch"], tuning, max_fret) for n in ns]
        if any(not c for c in candidate_lists):
            for n, c in zip(ns, candidate_lists):
                if not c:
                    unplayable.append({"pitch": n["pitch"], "name": pretty_midi.note_number_to_name(n["pitch"]),
                                       "time": round(n["start"], 3), "reason": f"标准把位范围外（最高 {max_fret} 品）"})
            continue
        if len(ns) > 6:
            chord_warnings.append({"time": round(group["anchor"], 3), "note_count": len(ns),
                                   "message": "同一时刻超过六个音，无法全部分配到六根弦；仅保留最容易分配的六个音。"})
            # Keep lower six pitches by default; remaining notes are reported.
            ordered = sorted(zip(ns, candidate_lists), key=lambda z: z[0]["pitch"])
            for n, _ in ordered[6:]:
                unplayable.append({"pitch": n["pitch"], "name": pretty_midi.note_number_to_name(n["pitch"]),
                                   "time": round(n["start"], 3), "reason": "同时发声音符超过六个"})
            ns = [x[0] for x in ordered[:6]]
            candidate_lists = [x[1] for x in ordered[:6]]

        best = None
        # Search string-distinct assignments; at most 6^6 combinations, pruned by uniqueness.
        def walk(i, chosen, used_strings):
            nonlocal best
            if i == len(ns):
                frets = [x[1] for x in chosen]
                center = sum(frets) / len(frets)
                span = max(frets) - min(frets) if frets else 0
                string_moves = 0.0
                for n, (s, f, _) in zip(ns, chosen):
                    old = previous_string_by_pitch.get(n["pitch"])
                    if old is not None:
                        string_moves += abs(old - s) * 0.25
                cost = (abs(center - previous_center) * 0.9 + span * 1.2 + center * 0.08
                        + sum(f * 0.025 for f in frets) + string_moves
                        + max(0, span - max_hand_span) * 3.0)
                if best is None or cost < best[0]:
                    best = (cost, list(chosen), center)
                return
            for cand in candidate_lists[i]:
                string, fret, _ = cand
                if string in used_strings:
                    continue
                # Early span pruning once at least two notes have been selected.
                if chosen and max([fret] + [x[1] for x in chosen]) - min([fret] + [x[1] for x in chosen]) > max_hand_span + 4:
                    continue
                walk(i + 1, chosen + [cand], used_strings | {string})
        walk(0, [], set())
        if best is None:
            for n in ns:
                unplayable.append({"pitch": n["pitch"], "name": pretty_midi.note_number_to_name(n["pitch"]),
                                   "time": round(n["start"], 3), "reason": "当前和弦无法在六根弦上同时分配"})
            continue
        _, choices, previous_center = best
        for n, (string_no, fret, _) in zip(ns, choices):
            assigned.append(TabNote(n["pitch"], pretty_midi.note_number_to_name(n["pitch"]),
                                    n["start"], n["end"], n["velocity"], string_no, fret,
                                    n["track"], n["index"]))
            previous_string_by_pitch[n["pitch"]] = string_no

    assigned.sort(key=lambda x: (x.start, x.string, x.pitch))
    if pm.time_signature_changes:
        ts = pm.time_signature_changes[0]
        time_signature = (int(ts.numerator), int(ts.denominator))
    else:
        time_signature = (4, 4)
    return {"notes": assigned, "unplayable": unplayable, "warnings": chord_warnings,
            "summary": {"source_note_count": len(raw), "tab_note_count": len(assigned),
                        "unplayable_count": len(unplayable), "chord_warning_count": len(chord_warnings),
                        "tuning": tuning_name, "max_fret": max_fret,
                        "time_signature": time_signature}}



def convert_midi_to_tab(midi_path: str | Path, tuning_name: str = "标准调弦 EADGBE",
                        max_fret: int = 22, max_hand_span: int = 5,
                        onset_tolerance: float = 0.045) -> dict:
    """Convert a MIDI file into playable guitar string/fret assignments."""
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    return _convert_pretty_midi(pm, tuning_name, max_fret, max_hand_span, onset_tolerance)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _read_musicxml_bytes(path: Path) -> bytes:
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path) as zf:
            container = ET.fromstring(zf.read("META-INF/container.xml"))
            rootfile = next((x for x in container.iter() if _local_name(x.tag) == "rootfile"), None)
            if rootfile is None:
                raise ValueError("MXL 压缩包缺少 META-INF/container.xml rootfile 信息。")
            return zf.read(rootfile.attrib["full-path"])
    return path.read_bytes()


def _musicxml_to_pretty_midi(path: str | Path) -> pretty_midi.PrettyMIDI:
    """Read score-partwise MusicXML/MXL note pitches and rhythmic positions."""
    p = Path(path)
    root = ET.fromstring(_read_musicxml_bytes(p))
    tag = _local_name(root.tag)
    if tag not in {"score-partwise", "score-timewise"}:
        raise ValueError("文件不是受支持的 MusicXML score-partwise/score-timewise 格式。")
    if tag == "score-timewise":
        raise ValueError("当前版本暂不支持 score-timewise；请在 MuseScore 中另存为普通 .musicxml（score-partwise）。")

    def child_text(node, wanted, default=None):
        for ch in list(node):
            if _local_name(ch.tag) == wanted:
                return ch.text or default
        return default

    tempos = []
    beats_per_measure = 4.0
    time_signature = (4, 4)
    for el in root.iter():
        name = _local_name(el.tag)
        if name == "sound" and el.attrib.get("tempo"):
            try: tempos.append(float(el.attrib["tempo"]))
            except ValueError: pass
        if name == "time":
            try:
                beats = int(child_text(el, "beats", "4"))
                beat_type = int(child_text(el, "beat-type", "4"))
                time_signature = (beats, beat_type)
                beats_per_measure = beats * 4.0 / beat_type
            except Exception:
                pass
    bpm = tempos[0] if tempos else 120.0
    bpm = max(30.0, min(300.0, bpm))
    seconds_per_beat = 60.0 / bpm
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    pm.time_signature_changes.append(pretty_midi.TimeSignature(time_signature[0], time_signature[1], 0.0))
    parts = [x for x in list(root) if _local_name(x.tag) == "part"]
    for pi, part in enumerate(parts):
        inst = pretty_midi.Instrument(program=24, name=f"MusicXML part {pi + 1}")
        measure_offset = 0.0
        divisions = 1.0
        pending_ties = {}
        for measure in [x for x in list(part) if _local_name(x.tag) == "measure"]:
            cursor = 0.0
            max_cursor = 0.0
            last_onset_by_voice = {}
            for element in list(measure):
                ename = _local_name(element.tag)
                if ename == "attributes":
                    d = child_text(element, "divisions")
                    if d:
                        try: divisions = max(1.0, float(d))
                        except ValueError: pass
                    t = next((x for x in list(element) if _local_name(x.tag) == "time"), None)
                    if t is not None:
                        try:
                            beats_per_measure = int(child_text(t, "beats", "4")) * 4.0 / int(child_text(t, "beat-type", "4"))
                        except Exception: pass
                elif ename == "backup":
                    dur = float(child_text(element, "duration", "0")) / divisions
                    cursor = max(0.0, cursor - dur)
                elif ename == "forward":
                    dur = float(child_text(element, "duration", "0")) / divisions
                    cursor += dur
                    max_cursor = max(max_cursor, cursor)
                elif ename == "note":
                    if any(_local_name(x.tag) == "rest" for x in list(element)):
                        dur = float(child_text(element, "duration", "0")) / divisions
                        if not any(_local_name(x.tag) == "chord" for x in list(element)):
                            cursor += dur
                        max_cursor = max(max_cursor, cursor)
                        continue
                    pitch_el = next((x for x in list(element) if _local_name(x.tag) == "pitch"), None)
                    if pitch_el is None:
                        continue
                    step = child_text(pitch_el, "step", "C")
                    octave = int(child_text(pitch_el, "octave", "4"))
                    alter = int(float(child_text(pitch_el, "alter", "0")))
                    pitch_classes = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
                    if step not in pitch_classes:
                        continue
                    midi_pitch = (octave + 1) * 12 + pitch_classes[step] + alter
                    dur_div = child_text(element, "duration")
                    if dur_div is not None:
                        dur_beats = max(0.04, float(dur_div) / divisions)
                    else:
                        typ = child_text(element, "type", "quarter")
                        dur_beats = {"whole": 4, "half": 2, "quarter": 1, "eighth": .5,
                                     "16th": .25, "32nd": .125, "64th": .0625}.get(typ, 1)
                        dots = sum(1 for x in list(element) if _local_name(x.tag) == "dot")
                        if dots:
                            dur_beats *= (2 - 0.5 ** dots)
                    voice = child_text(element, "voice", "1")
                    is_chord = any(_local_name(x.tag) == "chord" for x in list(element))
                    onset = last_onset_by_voice.get(voice, cursor) if is_chord else cursor
                    if not is_chord:
                        last_onset_by_voice[voice] = onset
                    start_sec = (measure_offset + onset) * seconds_per_beat
                    end_sec = start_sec + dur_beats * seconds_per_beat
                    midi_pitch = max(0, min(127, midi_pitch))
                    tie_types = set()
                    for tie_el in element.iter():
                        if _local_name(tie_el.tag) in {"tie", "tied"} and tie_el.attrib.get("type"):
                            tie_types.add(tie_el.attrib["type"])
                    tie_key = (voice, midi_pitch)
                    if "stop" in tie_types and tie_key in pending_ties:
                        prior = pending_ties[tie_key]
                        prior.end = max(prior.end, end_sec)
                        if "start" not in tie_types:
                            pending_ties.pop(tie_key, None)
                    else:
                        new_note = pretty_midi.Note(velocity=90, pitch=midi_pitch,
                                                    start=start_sec, end=max(start_sec + .02, end_sec))
                        inst.notes.append(new_note)
                        if "start" in tie_types:
                            pending_ties[tie_key] = new_note
                    if not is_chord:
                        cursor += dur_beats
                    max_cursor = max(max_cursor, cursor)
            measure_offset += max(beats_per_measure, max_cursor)
        if inst.notes:
            pm.instruments.append(inst)
    if not pm.instruments:
        raise ValueError("MusicXML 中没有读取到可转换的有音高音符。")
    return pm


def convert_score_to_tab(score_path: str | Path, tuning_name: str = "标准调弦 EADGBE",
                         max_fret: int = 22, max_hand_span: int = 5,
                         onset_tolerance: float = 0.045) -> dict:
    """Accept MIDI or MusicXML/MXL digital scores; scanned PDF/images are not supported."""
    p = Path(score_path)
    if p.suffix.lower() in {".mid", ".midi"}:
        pm = pretty_midi.PrettyMIDI(str(p))
    elif p.suffix.lower() in {".musicxml", ".xml", ".mxl"}:
        pm = _musicxml_to_pretty_midi(p)
    else:
        raise ValueError("仅支持 MIDI、MusicXML 或 MXL；扫描版 PDF/图片需要先做 OCR 乐谱识别。")
    return _convert_pretty_midi(pm, tuning_name, max_fret, max_hand_span, onset_tolerance)

def render_ascii_tab(result: dict, seconds_per_column: float = 0.22) -> str:
    notes: list[TabNote] = result["notes"]
    if not notes:
        return "没有可映射到当前调弦/品位范围的音符。"
    start0 = min(n.start for n in notes)
    end0 = max(n.end for n in notes)
    width = max(1, int(math.ceil((end0 - start0) / seconds_per_column)) + 1)
    grid = [["---" for _ in range(width)] for _ in range(6)]
    # Place attacks at the nearest time column. This is a compact overview, not rhythm-engraved notation.
    for n in notes:
        col = int(round((n.start - start0) / seconds_per_column))
        row = 6 - n.string
        token = str(n.fret)
        if len(token) == 1:
            token = f"-{token}-"
        elif len(token) == 2:
            token = f"{token}-"
        else:
            token = token[:3]
        grid[row][col] = token
    labels = ["e", "B", "G", "D", "A", "E"]
    lines = ["时间起点：%.2fs；每列约 %.2fs（概览网格，不代表精确节奏）" % (start0, seconds_per_column)]
    for label, cells in zip(labels, grid):
        lines.append(label + "|" + "".join(cells) + "|")
    return "\n".join(lines)


def write_tab_files(result: dict, output_dir: str | Path, tempo_bpm: float = 120.0,
                    beats_per_measure: float | None = None) -> list[Path]:
    ts = result.get("summary", {}).get("time_signature", (4, 4))
    numerator, denominator = int(ts[0]), int(ts[1])
    if beats_per_measure is None:
        beats_per_measure = numerator * 4.0 / denominator
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    notes: list[TabNote] = result["notes"]
    txt = out / "guitar_tab.txt"
    txt.write_text(render_ascii_tab(result), encoding="utf-8")
    csv_path = out / "guitar_tab_events.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["start_seconds", "end_seconds", "pitch", "string", "fret", "velocity", "track"])
        for n in notes:
            w.writerow([f"{n.start:.4f}", f"{n.end:.4f}", n.pitch_name, n.string, n.fret, n.velocity, n.track])

    # Create a MusicXML TAB staff with explicit string/fret technical notation.
    score = ET.Element("score-partwise", version="4.0")
    work = ET.SubElement(score, "work")
    ET.SubElement(work, "work-title").text = "Guitar Tablature"
    part_list = ET.SubElement(score, "part-list")
    sp = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(sp, "part-name").text = "Guitar TAB"
    inst = ET.SubElement(sp, "score-instrument", id="P1-I1")
    ET.SubElement(inst, "instrument-name").text = "Guitar"
    part = ET.SubElement(score, "part", id="P1")

    divisions = 960
    qpm = max(30.0, min(300.0, float(tempo_bpm)))
    beat_sec = 60.0 / qpm
    if notes:
        max_beat = max(n.end for n in notes) / beat_sec
    else:
        max_beat = 0
    measure_count = max(1, int(math.ceil(max_beat / beats_per_measure)))
    by_measure = defaultdict(list)
    for n in notes:
        start_beat = n.start / beat_sec
        end_beat = max(start_beat + 0.05, n.end / beat_sec)
        cursor = start_beat
        while cursor < end_beat - 1e-6:
            measure_idx = int(cursor // beats_per_measure)
            measure_end = (measure_idx + 1) * beats_per_measure
            seg_end = min(end_beat, measure_end)
            by_measure[measure_idx].append({"note": n, "start": cursor - measure_idx * beats_per_measure,
                                            "duration": max(1, int(round((seg_end - cursor) * divisions))),
                                            "tie_start": seg_end < end_beat - 1e-6,
                                            "tie_stop": cursor > start_beat + 1e-6})
            cursor = seg_end

    step_names = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]
    alters = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
    for mi in range(measure_count):
        measure = ET.SubElement(part, "measure", number=str(mi + 1))
        if mi == 0:
            attrs = ET.SubElement(measure, "attributes")
            ET.SubElement(attrs, "divisions").text = str(divisions)
            key = ET.SubElement(attrs, "key")
            ET.SubElement(key, "fifths").text = "0"
            time = ET.SubElement(attrs, "time")
            ET.SubElement(time, "beats").text = str(numerator)
            ET.SubElement(time, "beat-type").text = str(denominator)
            clef = ET.SubElement(attrs, "clef")
            ET.SubElement(clef, "sign").text = "TAB"
            ET.SubElement(clef, "line").text = "5"
            details = ET.SubElement(attrs, "staff-details", **{"number": "1", "print-object": "yes"})
            ET.SubElement(details, "staff-lines").text = "6"
            # MusicXML line 1 is the highest string.
            for line, midi_open in enumerate(reversed(TUNINGS["标准调弦 EADGBE"]), start=1):
                tn = ET.SubElement(details, "staff-tuning", line=str(line))
                pc = midi_open % 12
                ET.SubElement(tn, "tuning-step").text = step_names[pc]
                if alters[pc]:
                    ET.SubElement(tn, "tuning-alter").text = str(alters[pc])
                ET.SubElement(tn, "tuning-octave").text = str(midi_open // 12 - 1)
            direction = ET.SubElement(measure, "direction", placement="above")
            dtype = ET.SubElement(direction, "direction-type")
            met = ET.SubElement(dtype, "metronome")
            ET.SubElement(met, "beat-unit").text = "quarter"
            ET.SubElement(met, "per-minute").text = f"{qpm:.2f}"
            ET.SubElement(direction, "sound", tempo=f"{qpm:.2f}")

        segments = sorted(by_measure.get(mi, []), key=lambda x: (x["start"], x["note"].pitch))
        # Group equal-onset notes to form chords; use backup/forward to place each group on the timeline.
        groups = []
        for seg in segments:
            if not groups or abs(seg["start"] - groups[-1]["start"]) > 0.008:
                groups.append({"start": seg["start"], "segments": [seg]})
            else:
                groups[-1]["segments"].append(seg)
        cursor = 0
        for group in groups:
            start_tick = int(round(group["start"] * divisions))
            delta = start_tick - cursor
            if delta > 0:
                forward = ET.SubElement(measure, "forward")
                ET.SubElement(forward, "duration").text = str(delta)
            elif delta < 0:
                backup = ET.SubElement(measure, "backup")
                ET.SubElement(backup, "duration").text = str(-delta)
            max_dur = 0
            for j, seg in enumerate(sorted(group["segments"], key=lambda x: x["note"].pitch)):
                n = seg["note"]
                note_el = ET.SubElement(measure, "note")
                if j:
                    ET.SubElement(note_el, "chord")
                pitch_el = ET.SubElement(note_el, "pitch")
                pc = n.pitch % 12
                ET.SubElement(pitch_el, "step").text = step_names[pc]
                if alters[pc]:
                    ET.SubElement(pitch_el, "alter").text = str(alters[pc])
                ET.SubElement(pitch_el, "octave").text = str(n.pitch // 12 - 1)
                ET.SubElement(note_el, "duration").text = str(seg["duration"])
                ET.SubElement(note_el, "voice").text = "1"
                # Choose the closest conventional note value for readable engraving;
                # the exact <duration> above remains the authoritative playback length.
                beats = seg["duration"] / divisions
                note_types = [(4.0, "whole"), (2.0, "half"), (1.0, "quarter"),
                              (0.5, "eighth"), (0.25, "16th"), (0.125, "32nd"), (0.0625, "64th")]
                choices = []
                for base, label in note_types:
                    for dots, factor in [(0, 1.0), (1, 1.5), (2, 1.75)]:
                        choices.append((abs(math.log(max(beats, 1e-5) / (base * factor))), label, dots))
                _, note_type, dot_count = min(choices, key=lambda x: x[0])
                ET.SubElement(note_el, "type").text = note_type
                for _ in range(dot_count):
                    ET.SubElement(note_el, "dot")
                notations = ET.SubElement(note_el, "notations")
                if seg["tie_start"]:
                    ET.SubElement(note_el, "tie", type="start")
                    ET.SubElement(notations, "tied", type="start")
                if seg["tie_stop"]:
                    ET.SubElement(note_el, "tie", type="stop")
                    ET.SubElement(notations, "tied", type="stop")
                technical = ET.SubElement(notations, "technical")
                ET.SubElement(technical, "string").text = str(n.string)
                ET.SubElement(technical, "fret").text = str(n.fret)
                max_dur = max(max_dur, seg["duration"])
            cursor = start_tick + max_dur
        ET.SubElement(measure, "barline", location="right")

    xml_path = out / "guitar_tab.musicxml"
    ET.indent(score, space="  ")
    ET.ElementTree(score).write(xml_path, encoding="utf-8", xml_declaration=True)
    return [txt, csv_path, xml_path]
