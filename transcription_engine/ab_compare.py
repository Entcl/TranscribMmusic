"""Non-destructive cleanup A/B validation and audition helpers.

The existing recognition, beat, quantization and cleanup rules stay untouched.
This module reuses the evidence grids captured by one transcription run to
produce the original/off, light and medium note sets, compares their layout
statistics, writes separate MIDI copies, renders all three MIDI files through
the same deterministic instrument and extracts local source-audio clips for
filtered notes.  Original MIDI files are never overwritten.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile as sf

from . import __version__
from .audio_loader import load_audio
from .config import CleanupMode, TranscriptionConfig
from .diagnostics import utc_now_iso, write_json
from .errors import MidiValidationError
from .midi_export import export_midi
from .midi_io import apply_sustain_pedal, read_midi_file
from .midi_validation import validate_midi
from .models import NoteEvent, TranscriptionResult
from .note_cleanup import cleanup_notes
from .synthetic import DEFAULT_SR, render_notes

AB_MODES: tuple[str, ...] = ("off", "light", "medium")
AB_MODE_LABELS: dict[str, str] = {
    "off": "原始 (off)",
    "light": "轻度 (light)",
    "medium": "中度 (medium)",
}
_PITCH_CLASS_NAMES = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)
_DURATION_EDGES: tuple[float | None, ...] = (
    0.0,
    0.05,
    0.10,
    0.20,
    0.30,
    0.50,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
    5.0,
    None,
)


def pitch_to_name(pitch: int) -> str:
    """Return scientific pitch notation, e.g. MIDI 60 -> ``C4``."""

    value = int(pitch)
    return f"{_PITCH_CLASS_NAMES[value % 12]}{value // 12 - 1}"


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _round_or_none(value: float | None, digits: int = 6) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def _core_signature(note: NoteEvent) -> tuple[Any, ...]:
    return (
        int(note.pitch),
        float(note.start),
        float(note.end),
        int(note.velocity),
        int(note.voice),
    )


def _duration_histogram(durations: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lower, upper in zip(_DURATION_EDGES[:-1], _DURATION_EDGES[1:]):
        left = float(lower or 0.0)
        if upper is None:
            mask = durations >= left
            label = f"≥{left:g}s"
        else:
            right = float(upper)
            mask = (durations >= left) & (durations < right)
            label = f"{left:g}–{right:g}s"
        rows.append(
            {
                "label": label,
                "lower_s": left,
                "upper_s": None if upper is None else float(upper),
                "count": int(np.count_nonzero(mask)),
            }
        )
    return rows


def summarize_notes(notes: Sequence[NoteEvent]) -> dict[str, Any]:
    """Note count, voice count, pitch range and duration distribution."""

    note_list = list(notes)
    durations = np.asarray([float(note.duration) for note in note_list], dtype=np.float64)
    pitches = [int(note.pitch) for note in note_list]
    voices = sorted({int(note.voice) for note in note_list})
    if len(durations):
        duration_summary: dict[str, Any] = {
            "min": round(float(np.min(durations)), 6),
            "max": round(float(np.max(durations)), 6),
            "mean": round(float(np.mean(durations)), 6),
            "median": round(float(np.median(durations)), 6),
            "total": round(float(np.sum(durations)), 6),
            "p10": round(float(np.percentile(durations, 10)), 6),
            "p25": round(float(np.percentile(durations, 25)), 6),
            "p75": round(float(np.percentile(durations, 75)), 6),
            "p90": round(float(np.percentile(durations, 90)), 6),
        }
    else:
        duration_summary = {
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "total": 0.0,
            "p10": None,
            "p25": None,
            "p75": None,
            "p90": None,
        }
    if pitches:
        pitch_range: dict[str, Any] = {
            "min": min(pitches),
            "max": max(pitches),
            "min_name": pitch_to_name(min(pitches)),
            "max_name": pitch_to_name(max(pitches)),
            "semitones": max(pitches) - min(pitches),
        }
    else:
        pitch_range = {
            "min": None,
            "max": None,
            "min_name": None,
            "max_name": None,
            "semitones": None,
        }
    return {
        "note_count": len(note_list),
        "voice_count": len(voices),
        "voices": voices,
        "pitch_range": pitch_range,
        "duration_s": duration_summary,
        "duration_histogram": _duration_histogram(durations),
    }


def compute_cleanup_variants(result: TranscriptionResult) -> dict[str, dict[str, Any]]:
    """Return off/light/medium results for the same transcription evidence.

    Recognition is not re-run; each variant applies the existing untouched
    ``cleanup_notes`` rules to the same raw notes and evidence grids.
    """

    evidence = getattr(result, "cleanup_evidence", None)
    if not evidence or "notes" not in evidence:
        raise ValueError(
            "result has no cleanup_evidence; run the pipeline with the current "
            "engine or compare completed outputs instead"
        )
    config = (
        result.config
        if isinstance(result.config, TranscriptionConfig)
        else TranscriptionConfig.from_mapping(result.config or {})
    )
    notes = list(evidence["notes"])
    variants: dict[str, dict[str, Any]] = {}
    for mode in (CleanupMode.OFF, CleanupMode.LIGHT, CleanupMode.MEDIUM):
        outcome = cleanup_notes(
            notes,
            config=config,
            mode=mode,
            fundamental_energy=evidence.get("fundamental_energy"),
            energy_times=evidence.get("energy_times"),
            onset_analysis=evidence.get("onset_analysis"),
            pitch_onset_activations=evidence.get("pitch_onset_activations"),
            pitch_times=evidence.get("pitch_times"),
        )
        variants[mode.value] = {"notes": outcome.notes, "report": outcome.report}
        # Retain the same shared beat grid for every variant so the report can
        # prove that no cleanup mode recomputed or replaced rhythm information.
        variants[mode.value]["beat_grid"] = result.beat_grid
    return variants


def _source_duration(result: TranscriptionResult) -> float:
    value = (
        (result.diagnostics or {}).get("input", {}).get("duration_s")
        if isinstance(result.diagnostics, dict)
        else None
    )
    if isinstance(value, (int, float)) and float(value) > 0:
        return float(value)
    return float(max((note.end for note in result.notes), default=0.0))


def build_comparison(
    result: TranscriptionResult,
    variants: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build the JSON-serialisable A/B comparison payload."""

    source_duration = _source_duration(result)
    raw_notes = list(variants["off"]["notes"])
    raw_input_notes = list(result.notes)
    raw_equals_off = raw_notes == raw_input_notes
    raw_counts = Counter(_core_signature(note) for note in raw_input_notes)
    subset_results = {}
    for mode in AB_MODES:
        kept_counts = Counter(
            _core_signature(note) for note in variants[mode]["notes"]
        )
        subset_results[mode] = (
            raw_equals_off
            if mode == "off"
            else all(
                count <= raw_counts.get(key, 0) for key, count in kept_counts.items()
            )
        )
    surviving_notes_exact_subset = all(subset_results.values())
    beat_grid_reused = all(
        variants[mode].get("beat_grid") is result.beat_grid for mode in AB_MODES
    )
    safety = {
        "raw_equals_off": raw_equals_off,
        "surviving_notes_are_exact_raw_subset": surviving_notes_exact_subset,
        "timing_pitch_velocity_voice_unchanged": surviving_notes_exact_subset,
        "beat_grid_reused_from_single_run": beat_grid_reused,
    }
    raw_stats = summarize_notes(raw_notes)
    modes: dict[str, Any] = {}
    for mode in AB_MODES:
        entry = variants[mode]
        notes = list(entry["notes"])
        report = entry["report"]
        stats = summarize_notes(notes)
        filtered: list[dict[str, Any]] = []
        for item in report.filtered_notes:
            row = dict(item)
            row["pitch_name"] = pitch_to_name(int(item["pitch"]))
            row["time_position"] = {
                "start_s": round(float(item["start"]), 6),
                "end_s": round(float(item["end"]), 6),
                "start_ratio": (
                    round(float(item["start"]) / source_duration, 5)
                    if source_duration > 0
                    else None
                ),
                "end_ratio": (
                    round(float(item["end"]) / source_duration, 5)
                    if source_duration > 0
                    else None
                ),
            }
            filtered.append(row)
        raw_duration = raw_stats["duration_s"]
        delta_duration = {
            key: (
                round(float(stats["duration_s"][key]) - float(raw_duration[key]), 6)
                if stats["duration_s"][key] is not None and raw_duration[key] is not None
                else None
            )
            for key in ("min", "max", "mean", "median", "p10", "p90")
        }
        modes[mode] = {
            "label": AB_MODE_LABELS[mode],
            "cleanup_mode": report.mode,
            "applied": bool(report.applied),
            "stats": stats,
            "delta_vs_raw": {
                "note_count": stats["note_count"] - raw_stats["note_count"],
                "voice_count": stats["voice_count"] - raw_stats["voice_count"],
                "pitch_min": (
                    None
                    if stats["pitch_range"]["min"] is None
                    or raw_stats["pitch_range"]["min"] is None
                    else stats["pitch_range"]["min"] - raw_stats["pitch_range"]["min"]
                ),
                "pitch_max": (
                    None
                    if stats["pitch_range"]["max"] is None
                    or raw_stats["pitch_range"]["max"] is None
                    else stats["pitch_range"]["max"] - raw_stats["pitch_range"]["max"]
                ),
                "duration_s": delta_duration,
            },
            "removed_count": int(report.removed_count),
            "suspect_marked_count": int(report.suspect_marked_count),
            "removed_by_code": dict(report.removed_by_code),
            "marked_by_code": dict(report.marked_by_code),
            "filtered_notes": filtered,
        }
    return {
        "report_type": "cleanup_ab_comparison",
        "created_at": utc_now_iso(),
        "engine_version": __version__,
        "source": {
            "input_path": result.input_path,
            "duration_s": round(source_duration, 6),
            "pitch_backend": result.pitch_backend,
        },
        "raw_equals_off": raw_equals_off,
        "note": (
            "off/原始结果与 raw.mid 完全一致；light/medium 仅从同一批原始音符中"
            "保守过滤，不改变保留音符的起止时间、音高、力度或声部；变体 MIDI 与"
            "试听音频均写入独立目录，不覆盖原始 MIDI。"
        ),
        "modes": modes,
        "safety": safety,
        "artifacts": {"midi": {}, "rendered_audio": {}, "clips": {}},
    }


def _ensure_writable_target(path: Path, protected: set[Path], *, overwrite: bool) -> None:
    resolved = path.resolve()
    if resolved in protected:
        raise ValueError(f"refusing to overwrite protected original MIDI: {resolved}")
    if path.exists():
        for original in protected:
            try:
                if original.exists() and os.path.samefile(path, original):
                    raise ValueError(
                        f"refusing to overwrite hard-linked original MIDI: {resolved}"
                    )
            except OSError:
                continue
    if resolved.exists() and not overwrite:
        raise FileExistsError(
            f"refusing to overwrite existing file (set overwrite=True for A/B outputs): {resolved}"
        )


def write_variant_midis(
    result: TranscriptionResult,
    variants: dict[str, dict[str, Any]],
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, str]:
    """Write three separate variant MIDI files without touching originals."""

    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    protected = {
        Path(value).expanduser().resolve()
        for key, value in (result.files or {}).items()
        if key.endswith("_midi") and value
    }
    original_raw = (result.files or {}).get("raw_midi")
    if original_raw and Path(original_raw).is_file():
        protected.add(Path(original_raw).expanduser().resolve())
    targets = {
        "off": out / "raw_off.mid",
        "light": out / "cleaned_light.mid",
        "medium": out / "cleaned_medium.mid",
    }
    for target in targets.values():
        _ensure_writable_target(target, protected, overwrite=overwrite)
    if not original_raw or not Path(original_raw).is_file():
        raise FileNotFoundError(
            "result.files['raw_midi'] is required so the raw/off variant is a "
            "byte-for-byte copy of the untouched original MIDI"
        )
    # Raw/off is a literal copy of the untouched original exported MIDI.
    # Copy through a temporary file and replace the directory entry so an
    # existing hard link at the destination can never mutate the original.
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{targets['off'].name}.", suffix=".tmp", dir=targets["off"].parent
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        shutil.copyfile(Path(original_raw), tmp)
        os.replace(tmp, targets["off"])
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    exported_by_mode = {}
    for mode in ("light", "medium"):
        notes = list(variants[mode]["notes"])
        exported_by_mode[mode] = export_midi(
            targets[mode],
            notes,
            result.beat_grid,
            quantized=False,
            marker=f"cleanup_ab_{mode}",
        )
    for mode in AB_MODES:
        validation = validate_midi(
            targets[mode],
            list(variants[mode]["notes"]),
            expected_channel_by_voice=(
                exported_by_mode[mode].channel_by_voice
                if mode in exported_by_mode
                else None
            ),
        )
        if not validation.valid:
            raise MidiValidationError(
                f"A/B {mode} MIDI 回读验证失败: " + "; ".join(validation.errors)
            )
    return {mode: str(path) for mode, path in targets.items()}


def _write_wav_atomic(
    path: Path,
    samples: np.ndarray,
    sample_rate: int,
    *,
    subtype: str = "PCM_16",
    overwrite: bool = False,
) -> None:
    path = path.expanduser().resolve()
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing audio: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".wav", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        sf.write(str(tmp), np.asarray(samples, dtype=np.float32), int(sample_rate), subtype=subtype, format="WAV")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def render_midi_to_wav(
    midi_path: str | Path,
    wav_path: str | Path,
    *,
    duration_s: float | None = None,
    sample_rate: int = DEFAULT_SR,
    instrument: str = "piano",
    tail_s: float = 0.35,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render a standard MIDI file with the deterministic additive instrument."""

    midi_file = Path(midi_path).expanduser().resolve()
    target = Path(wav_path).expanduser().resolve()
    if target == midi_file:
        raise ValueError("wav_path must differ from midi_path")
    if target.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing audio: {target}")
    midi = read_midi_file(midi_file)
    sounding_notes = apply_sustain_pedal(
        midi.notes, midi.pedal_events, end_time_s=midi.duration_s
    )
    min_duration = max(
        [float(midi.duration_s)]
        + [float(note.end) for note in sounding_notes]
        + [0.0]
    ) + float(tail_s)
    # An explicit duration is shared by all A/B variants for sample-aligned
    # comparison; when omitted, cover the file plus a short release tail.
    render_duration = min_duration if duration_s is None else max(0.05, float(duration_s))
    audio = render_notes(
        sounding_notes,
        render_duration,
        sample_rate=int(sample_rate),
        default_instrument=instrument,
    )
    _write_wav_atomic(target, audio, int(sample_rate), overwrite=overwrite)
    return {
        "path": str(target),
        "midi_path": str(midi_file),
        "midi_sha256": _sha256_file(midi_file),
        "wav_sha256": _sha256_file(target),
        "note_count": len(midi.notes),
        "pedal_event_count": len(midi.pedal_events),
        "sustained_note_count": sum(
            1
            for original, sounding in zip(midi.notes, sounding_notes)
            if sounding.end > original.end
        ),
        "sample_rate": int(sample_rate),
        "duration_s": round(render_duration, 6),
        "instrument": instrument,
        "renderer": "transcription_engine.synthetic.render_notes (additive piano preset)",
    }


def render_variants_to_wav(
    midi_paths: dict[str, str],
    output_dir: str | Path,
    *,
    duration_s: float | None = None,
    sample_rate: int = DEFAULT_SR,
    instrument: str = "piano",
    tail_s: float = 0.35,
    overwrite: bool = False,
) -> dict[str, dict[str, Any]]:
    """Render raw/off, light and medium MIDI files with one shared sound source."""

    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    targets = {mode: out / f"rendered_{mode}.wav" for mode in AB_MODES}
    if not overwrite:
        for target in targets.values():
            if target.exists():
                raise FileExistsError(f"refusing to overwrite existing audio: {target}")
    parsed = {mode: read_midi_file(midi_paths[mode]) for mode in AB_MODES}
    if duration_s is None:
        shared_duration = max(
            [float(item.duration_s) for item in parsed.values()]
            + [float(note.end) for item in parsed.values() for note in item.notes]
            + [0.0]
        ) + float(tail_s)
    else:
        shared_duration = float(duration_s)
    shared_duration = max(0.05, shared_duration)
    rendered: dict[str, dict[str, Any]] = {}
    for mode in AB_MODES:
        target = targets[mode]
        rendered[mode] = render_midi_to_wav(
            midi_paths[mode],
            target,
            duration_s=shared_duration,
            sample_rate=sample_rate,
            instrument=instrument,
            tail_s=tail_s,
            overwrite=overwrite,
        )
    return rendered


def _clip_filename(mode: str, index: int, item: dict[str, Any]) -> str:
    return (
        f"{mode}_{index:03d}_p{int(item['pitch']):03d}_"
        f"{float(item['start']):07.3f}s.wav"
    )


def extract_filtered_clips(
    source_audio_path: str | Path,
    filtered_notes_by_mode: dict[str, Sequence[dict[str, Any]]],
    output_dir: str | Path,
    *,
    pre_s: float = 0.20,
    post_s: float = 0.25,
    sample_rate: int = DEFAULT_SR,
    fade_ms: float = 5.0,
    overwrite: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Extract local source-audio windows around filtered notes for audition."""

    if pre_s < 0 or post_s < 0:
        raise ValueError("pre_s and post_s must be non-negative")
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    planned: list[Path] = []
    for mode in ("off", "light", "medium"):
        for index, item in enumerate(filtered_notes_by_mode.get(mode, []) or [], start=1):
            planned.append(out / _clip_filename(mode, index, item))
    if not overwrite:
        for target in planned:
            if target.exists():
                raise FileExistsError(f"refusing to overwrite existing audio: {target}")
    source = Path(source_audio_path).expanduser().resolve()
    audio = load_audio(source, target_sample_rate=int(sample_rate), mono=True)
    samples = np.asarray(audio.samples, dtype=np.float32)
    sr = int(audio.sample_rate)
    duration = float(len(samples) / sr)
    result: dict[str, list[dict[str, Any]]] = {}
    for mode in ("off", "light", "medium"):
        rows: list[dict[str, Any]] = []
        for index, item in enumerate(filtered_notes_by_mode.get(mode, []) or [], start=1):
            row = dict(item)
            note_start = float(row["start"])
            note_end = float(row["end"])
            clip_start = max(0.0, note_start - float(pre_s))
            clip_end = min(duration, note_end + float(post_s))
            if clip_end <= clip_start:
                clip_start = max(0.0, min(duration - 0.01, note_start - float(pre_s)))
                clip_end = min(duration, clip_start + 0.1)
            first = int(round(clip_start * sr))
            last = max(first + 1, int(round(clip_end * sr)))
            first = min(first, len(samples) - 1)
            last = min(last, len(samples))
            clip = np.array(samples[first:last], dtype=np.float32, copy=True)
            fade = min(len(clip) // 2, int(round(float(fade_ms) / 1000.0 * sr)))
            if fade > 1:
                ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                clip[:fade] *= ramp
                clip[-fade:] *= ramp[::-1]
            filename = _clip_filename(mode, index, row)
            target = out / filename
            _write_wav_atomic(target, clip, sr, subtype="PCM_16", overwrite=overwrite)
            row["audition_clip"] = {
                "file": f"clips/{filename}",
                "source_audio": str(source),
                "clip_start_s": round(float(first) / sr, 6),
                "clip_end_s": round(float(last) / sr, 6),
                "clip_duration_s": round(float(len(clip)) / sr, 6),
                "pre_roll_s": float(pre_s),
                "post_roll_s": float(post_s),
                "sample_rate": sr,
            }
            rows.append(row)
        result[mode] = rows
    return result


def generate_cleanup_ab(
    result: TranscriptionResult,
    *,
    output_dir: str | Path,
    source_audio_path: str | Path | None = None,
    render_audio: bool = True,
    extract_clips: bool = True,
    overwrite: bool = False,
    render_sample_rate: int = DEFAULT_SR,
    instrument: str = "piano",
    pre_roll_s: float = 0.20,
    post_roll_s: float = 0.25,
) -> dict[str, Any]:
    """Create the complete A/B bundle in a separate output directory."""

    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    variants = compute_cleanup_variants(result)
    report = build_comparison(result, variants)
    failed_safety = [
        key
        for key, passed in report["safety"].items()
        if not bool(passed)
    ]
    if not report["raw_equals_off"] and "raw_equals_off" not in failed_safety:
        failed_safety.append("raw_equals_off")
    if failed_safety:
        raise ValueError(
            "cleanup A/B safety validation failed: " + ", ".join(failed_safety)
        )
    # Validate the clip source before creating any outputs.  A missing or
    # unreadable input must not leave a half-written bundle that blocks the
    # default no-overwrite retry.
    if extract_clips:
        clip_source = (
            Path(source_audio_path or result.input_path).expanduser().resolve()
        )
        load_audio(clip_source, target_sample_rate=int(render_sample_rate), mono=True)
    if not overwrite:
        planned = [
            out / "raw_off.mid",
            out / "cleaned_light.mid",
            out / "cleaned_medium.mid",
            out / "ab_report.json",
        ]
        if render_audio:
            planned.extend(out / "rendered" / f"rendered_{mode}.wav" for mode in AB_MODES)
        if extract_clips:
            for mode in AB_MODES:
                planned.extend(
                    out / "clips" / _clip_filename(mode, index, item)
                    for index, item in enumerate(
                        report["modes"][mode]["filtered_notes"], start=1
                    )
                )
        existing = [path for path in planned if path.exists()]
        if existing:
            raise FileExistsError(
                "refusing to overwrite existing A/B output(s): "
                + ", ".join(str(path) for path in existing[:5])
            )
    midi_paths = write_variant_midis(result, variants, out, overwrite=overwrite)
    report["artifacts"]["midi"] = {
        mode: Path(path).name for mode, path in midi_paths.items()
    }
    rendered: dict[str, dict[str, Any]] = {}
    if render_audio:
        rendered = render_variants_to_wav(
            midi_paths,
            out / "rendered",
            duration_s=max(_source_duration(result), 0.05),
            sample_rate=int(render_sample_rate),
            instrument=instrument,
            overwrite=overwrite,
        )
        report["artifacts"]["rendered_audio"] = {
            mode: f"rendered/{Path(meta['path']).name}"
            for mode, meta in rendered.items()
        }
    clips: dict[str, list[dict[str, Any]]] = {}
    if extract_clips:
        filtered = {
            mode: report["modes"][mode]["filtered_notes"] for mode in AB_MODES
        }
        source_audio = source_audio_path or result.input_path
        clips = extract_filtered_clips(
            source_audio,
            filtered,
            out / "clips",
            pre_s=pre_roll_s,
            post_s=post_roll_s,
            sample_rate=int(render_sample_rate),
            overwrite=overwrite,
        )
        for mode in AB_MODES:
            report["modes"][mode]["filtered_notes"] = clips.get(mode, [])
            report["artifacts"]["clips"][mode] = [
                row["audition_clip"]["file"] for row in clips.get(mode, [])
            ]
    report["artifacts"]["report"] = "ab_report.json"
    report_path = write_json(out / "ab_report.json", report)
    return {
        "report": report,
        "variants": variants,
        "midi_paths": midi_paths,
        "rendered": rendered,
        "clips": clips,
        "report_path": str(report_path),
        "output_dir": str(out),
    }


def run_cleanup_ab(
    audio_path: str | Path,
    *,
    config: TranscriptionConfig | None = None,
    output_dir: str | Path | None = None,
    progress: Any | None = None,
    model_manager: Any | None = None,
    render_audio: bool = True,
    extract_clips: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Transcribe once, keep raw outputs, and produce off/light/medium A/B files."""

    from .pipeline import run_pipeline

    input_path = Path(audio_path).expanduser().resolve()
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = (Path.cwd() / "ab_outputs" / f"{stamp}_{input_path.stem}").resolve()
    else:
        out = Path(output_dir).expanduser().resolve()
    if not overwrite and out.exists():
        conflicts = [
            path
            for path in (out / "base", out / "ab")
            if path.exists() and any(path.iterdir())
        ]
        if conflicts:
            raise FileExistsError(
                "refusing to reuse existing A/B output directory without overwrite=True: "
                + ", ".join(str(path) for path in conflicts)
            )
    out.mkdir(parents=True, exist_ok=True)
    base_dir = out / "base"
    result = run_pipeline(
        input_path,
        config=config,
        output_dir=base_dir,
        progress=progress,
        model_manager=model_manager,
    )
    bundle = generate_cleanup_ab(
        result,
        output_dir=out / "ab",
        source_audio_path=input_path,
        render_audio=render_audio,
        extract_clips=extract_clips,
        overwrite=overwrite,
    )
    bundle["result"] = result
    bundle["base_dir"] = str(base_dir)
    bundle["root_output_dir"] = str(out)
    return bundle
