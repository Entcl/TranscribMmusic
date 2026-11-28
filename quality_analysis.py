from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any
import json
import math

import numpy as np
import pretty_midi


def _notes(pm: pretty_midi.PrettyMIDI):
    rows = []
    for ti, inst in enumerate(pm.instruments):
        for ni, n in enumerate(inst.notes):
            rows.append({
                "track": ti, "note_index": ni, "pitch": int(n.pitch),
                "name": pretty_midi.note_number_to_name(int(n.pitch)),
                "start": float(n.start), "end": float(n.end),
                "duration": max(0.0, float(n.end - n.start)),
                "velocity": int(n.velocity), "program": int(inst.program),
                "instrument": inst.name or pretty_midi.program_to_instrument_name(inst.program),
            })
    return rows


def analyze_midi(midi_path: str | Path, audio_path: str | Path | None = None) -> dict[str, Any]:
    """Conservative diagnostics. It never changes the source MIDI."""
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    notes = _notes(pm)
    if not notes:
        return {"summary": {"note_count": 0, "duration_seconds": pm.get_end_time()},
                "issues": [{"severity": "error", "code": "NO_NOTES", "message": "MIDI 中没有音符事件。"}],
                "metrics": {}, "notes": []}

    durations = np.asarray([x["duration"] for x in notes], dtype=float)
    velocities = [x["velocity"] for x in notes]
    pitches = [x["pitch"] for x in notes]
    starts = np.asarray(sorted(x["start"] for x in notes), dtype=float)
    issues: list[dict[str, Any]] = []

    unique_vel = sorted(set(velocities))
    if len(unique_vel) == 1:
        issues.append({"severity": "warning", "code": "CONSTANT_VELOCITY",
                       "message": f"全部 {len(notes)} 个音符力度均为 {unique_vel[0]}；动态强弱没有被转录出来。",
                       "count": len(notes)})
    elif len(unique_vel) <= 3:
        issues.append({"severity": "info", "code": "LOW_VELOCITY_VARIATION",
                       "message": f"力度只有 {len(unique_vel)} 个不同取值，动态层次可能不足。"})

    # Long-note flag is deliberately advisory: sustained notes can be musically valid.
    long_threshold = max(2.0, float(np.quantile(durations, 0.99)))
    long_notes = [x for x in notes if x["duration"] >= long_threshold]
    if long_notes:
        issues.append({"severity": "warning", "code": "LONG_NOTES",
                       "message": f"发现 {len(long_notes)} 个持续时间 ≥ {long_threshold:.2f}s 的长音；可能是踏板/持续音，也可能是重复音被合并，需结合音频复核。",
                       "count": len(long_notes), "threshold_seconds": round(long_threshold, 3)})

    # Same-pitch overlapping notes are suspicious but not always invalid.
    by_pitch: dict[int, list[dict[str, Any]]] = {}
    for x in notes:
        by_pitch.setdefault(x["pitch"], []).append(x)
    overlaps = []
    for pitch, arr in by_pitch.items():
        arr.sort(key=lambda x: x["start"])
        for a, b in zip(arr, arr[1:]):
            if b["start"] < a["end"] - 0.03:
                overlaps.append((pitch, a["start"], a["end"], b["start"], b["end"]))
    if overlaps:
        issues.append({"severity": "warning", "code": "SAME_PITCH_OVERLAP",
                       "message": f"发现 {len(overlaps)} 组同音高音符时间重叠，可能影响重复音切分。",
                       "count": len(overlaps)})

    tempo_times, tempi = pm.get_tempo_changes()
    tempo_values = [float(x) for x in tempi if math.isfinite(float(x))]
    tempo_anomaly = len(tempo_values) > 1 and (len(tempo_values) > max(8, len(notes) * 0.03) or
                     (tempo_values and np.std(tempo_values) > 8.0))
    if tempo_anomaly:
        issues.append({"severity": "warning", "code": "TEMPO_MAP_UNSTABLE",
                       "message": f"MIDI 含 {len(tempo_values)} 个速度事件，速度标准差约 {np.std(tempo_values):.1f} BPM；可能是转录器写入的局部时间映射，不宜直接当作真实演奏速度。",
                       "count": len(tempo_values)})

    if len(pm.key_signature_changes) == 0:
        issues.append({"severity": "info", "code": "NO_KEY_SIGNATURE", "message": "未写入调号；不代表音乐没有调性。"})
    if len(pm.time_signature_changes) == 0:
        issues.append({"severity": "info", "code": "NO_TIME_SIGNATURE", "message": "未写入拍号；后续排版五线谱时需要估计或由用户指定。"})

    audio_result = None
    if audio_path:
        try:
            import librosa
            y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
            onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=256)
            onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr,
                                                      hop_length=256, backtrack=False)
            onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=256)
            candidates = []
            for x in long_notes:
                inside = onset_times[(onset_times > x["start"] + 0.12) & (onset_times < x["end"] - 0.12)]
                if len(inside):
                    candidates.append({"pitch": x["name"], "start": round(x["start"], 3),
                                       "end": round(x["end"], 3),
                                       "possible_internal_onsets": [round(float(t), 3) for t in inside[:12]]})
            audio_result = {"duration_seconds": round(len(y) / sr, 3),
                            "audio_onset_count": int(len(onset_times)),
                            "long_note_internal_onset_candidates": candidates,
                            "caution": "音频起音检测只提供复核线索；鼓点、和弦换音、泛音也可能产生起音，不会自动拆分 MIDI 音符。"}
            if candidates:
                issues.append({"severity": "warning", "code": "POSSIBLE_MERGED_REPEATS",
                               "message": f"音频起音检测在 {len(candidates)} 个长音内部发现额外起音候选；这些位置值得人工试听，但不能直接认定为漏掉的重复音。",
                               "count": len(candidates)})
        except Exception as exc:
            audio_result = {"error": str(exc), "caution": "未完成音频辅助分析；纯 MIDI 检查仍然有效。"}

    summary = {
        "note_count": len(notes), "track_count": len(pm.instruments),
        "duration_seconds": round(float(pm.get_end_time()), 3),
        "pitch_min": min(pitches), "pitch_max": max(pitches),
        "pitch_min_name": pretty_midi.note_number_to_name(min(pitches)),
        "pitch_max_name": pretty_midi.note_number_to_name(max(pitches)),
        "velocity_min": min(velocities), "velocity_max": max(velocities),
        "velocity_unique_count": len(unique_vel),
        "note_duration_median": round(float(np.median(durations)), 3),
        "note_duration_p95": round(float(np.quantile(durations, 0.95)), 3),
        "note_duration_max": round(float(np.max(durations)), 3),
        "tempo_event_count": len(tempo_values),
        "tempo_median_bpm": round(float(np.median(tempo_values)), 2) if tempo_values else None,
        "key_signature_count": len(pm.key_signature_changes),
        "time_signature_count": len(pm.time_signature_changes),
    }
    return {"summary": summary, "issues": issues, "metrics": {
        "duration_threshold_for_long_notes": round(long_threshold, 3),
        "long_note_count": len(long_notes), "same_pitch_overlap_count": len(overlaps),
        "velocity_values": unique_vel,
    }, "audio_analysis": audio_result, "notes": notes}


def write_quality_report(report: dict[str, Any], output_dir: str | Path) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "quality_report.json"
    csv_path = out / "note_events.csv"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    import csv
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        rows = report.get("notes", [])
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["track", "note_index", "pitch", "name", "start", "end", "duration", "velocity", "program", "instrument"])
        writer.writeheader()
        writer.writerows(rows)
    return [json_path, csv_path]
