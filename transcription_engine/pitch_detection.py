"""Polyphonic pitch backends.

High-accuracy mode uses Spotify Basic Pitch's NMP network through ONNX with
chunked 2-second windows.  Fast mode uses the engine's own harmonic CQT
fixed-dictionary KL-NMF path.  Both return an 88-pitch activation matrix for
every frame; neither selects only one pitch per frame.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import RecognitionMode, TranscriptionConfig
from .errors import PitchDetectionError
from .model_manager import BASIC_PITCH_ONNX, DownloadProgress, ModelManager
from .models import MIDI_PITCH_COUNT, PitchAnalysis
from .polyphonic_analysis import (
    analyze_cqt_harmonic,
    compute_cqt_pitch_energy,
    derive_onset_activations,
)

# Constants from Basic Pitch 0.4.0 (Apache-2.0), kept local to avoid importing
# its TensorFlow-oriented Python package.
BP_SAMPLE_RATE = 22050
BP_FFT_HOP = 256
BP_FPS = BP_SAMPLE_RATE / BP_FFT_HOP  # 86.1328125, not the integer floor 86
BP_AUDIO_N_SAMPLES = 43844
BP_ANNOT_N_FRAMES = 172
BP_OVERLAP_FRAMES = 30
BP_OVERLAP_SAMPLES = BP_OVERLAP_FRAMES * BP_FFT_HOP
BP_NOTE_OUTPUT = "StatefulPartitionedCall:1"
BP_ONSET_OUTPUT = "StatefulPartitionedCall:2"
BP_INPUT_NAME = "serving_default_input_2:0"
BP_TRIMMED_FRAMES = BP_ANNOT_N_FRAMES - BP_OVERLAP_FRAMES


def _aligned_window_frames(
    start_sample: int,
    n_frames: int,
    *,
    trimmed_frames: int = BP_TRIMMED_FRAMES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map one trimmed model window onto the uniform 256-sample frame grid.

    Window starts are at 36,164-sample multiples, i.e. 141.265625 model-frame
    hops.  Treating the 142 retained frames as nearest integer indices shifts
    every window by up to half a frame (5.8 ms).  Return fractional linear
    interpolation weights at the *true* frame positions instead.
    """
    if trimmed_frames < 1 or n_frames < 1:
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float32)
        return empty_i, empty_i.copy(), empty_i.copy(), empty_f
    base = float(start_sample) / float(BP_FFT_HOP)
    first = max(0, int(math.ceil(base - 0.5)))
    last = min(n_frames - 1, int(math.floor(base + trimmed_frames - 1 + 0.5)))
    if first > last:
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float32)
        return empty_i, empty_i.copy(), empty_i.copy(), empty_f
    indices = np.arange(first, last + 1, dtype=np.int64)
    positions = np.clip(indices.astype(np.float64) - base, 0.0, float(trimmed_frames - 1))
    lower = np.floor(positions).astype(np.int64)
    upper = np.minimum(lower + 1, trimmed_frames - 1)
    fraction = (positions - lower).astype(np.float32)
    return indices, lower, upper, fraction


@dataclass
class ProviderSelection:
    requested_device: str
    available: list[str]
    used: list[str]
    fallback: bool
    warning: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_device": self.requested_device,
            "available": list(self.available),
            "used": list(self.used),
            "fallback": self.fallback,
            "warning": self.warning,
        }


def _looks_like_cuda_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(
        token in text
        for token in (
            "out of memory",
            "bfc",
            "cuda alloc",
            "cuda failed",
            "cuda error",
            "memory allocation",
        )
    )


class BasicPitchONNXBackend:
    """Chunked Basic Pitch NMP model inference with CPU/CUDA fallback."""

    name = "basic_pitch_onnx"
    model_id = BASIC_PITCH_ONNX.id

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "auto",
        batch_size: int = 4,
    ):
        path = Path(model_path).expanduser().resolve()
        if not path.is_file():
            raise PitchDetectionError(
                f"Basic Pitch ONNX 模型不存在: {path}。请先通过 ModelManager 下载。"
            )
        self.model_path = path
        self._device_request = str(device).lower()
        if self._device_request not in {"auto", "cpu", "cuda"}:
            raise PitchDetectionError(f"未知 device: {device!r}")
        self._batch_size = max(1, int(batch_size))
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise PitchDetectionError(
                "高精度模式需要 onnxruntime。请安装 requirements_transcription.txt。"
            ) from exc
        self._ort = ort
        self._warnings: list[str] = []
        self._available = list(ort.get_available_providers())
        self._session: Any = None
        self._providers_used: list[str] = []
        self._fallback = False
        self._create_session(self._device_request)
        outputs = {item.name for item in self._session.get_outputs()}
        inputs = {item.name for item in self._session.get_inputs()}
        missing = {BP_NOTE_OUTPUT, BP_ONSET_OUTPUT} - outputs
        if missing:
            raise PitchDetectionError(
                f"ONNX 模型输出不符合 Basic Pitch NMP 约定，缺少 {sorted(missing)}；"
                f"发现输出: {sorted(outputs)}"
            )
        if BP_INPUT_NAME not in inputs:
            raise PitchDetectionError(
                f"ONNX 模型输入不符合约定，缺少 {BP_INPUT_NAME}；发现输入: {sorted(inputs)}"
            )

    def _create_session(self, requested: str) -> None:
        available = self._available
        has_cuda = "CUDAExecutionProvider" in available
        providers: list[str]
        if requested == "cpu":
            providers = ["CPUExecutionProvider"]
        elif has_cuda:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif requested == "cuda":
            providers = ["CPUExecutionProvider"]
            self._fallback = True
            self._warnings.append(
                "请求 CUDA，但 onnxruntime 未提供 CUDAExecutionProvider；已回退 CPU。"
            )
        else:
            providers = ["CPUExecutionProvider"]
        options = self._ort.SessionOptions()
        options.intra_op_num_threads = max(1, min(8, os.cpu_count() or 4))
        options.inter_op_num_threads = 1
        options.graph_optimization_level = self._ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            self._session = self._ort.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=providers,
            )
        except Exception as first_exc:
            if providers[0] == "CPUExecutionProvider":
                raise PitchDetectionError(
                    f"加载 Basic Pitch ONNX 失败: {type(first_exc).__name__}: {first_exc}"
                ) from first_exc
            self._warnings.append(
                f"CUDA 会话创建失败，已回退 CPU: {type(first_exc).__name__}: {first_exc}"
            )
            self._fallback = True
            try:
                self._session = self._ort.InferenceSession(
                    str(self.model_path),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
            except Exception as cpu_exc:
                raise PitchDetectionError(
                    f"CUDA 与 CPU 会话均加载失败: {type(cpu_exc).__name__}: {cpu_exc}"
                ) from cpu_exc
        self._providers_used = list(self._session.get_providers())
        if requested == "cuda" and "CUDAExecutionProvider" not in self._providers_used:
            self._fallback = True
            if not any("CUDA" in item for item in self._warnings):
                self._warnings.append("CUDA 会话未激活 CUDAExecutionProvider，实际使用 CPU。")

    def _run_onnx(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        try:
            values = self._session.run(
                [BP_ONSET_OUTPUT, BP_NOTE_OUTPUT],
                {BP_INPUT_NAME: batch},
            )
        except Exception as exc:
            using_cuda = "CUDAExecutionProvider" in self._providers_used
            if using_cuda and _looks_like_cuda_oom(exc):
                self._warnings.append(
                    f"CUDA 推理显存不足，已自动回退 CPU 并重试当前窗口: {exc}"
                )
                self._fallback = True
                previous = self._providers_used
                self._create_session("cpu")
                try:
                    values = self._session.run(
                        [BP_ONSET_OUTPUT, BP_NOTE_OUTPUT],
                        {BP_INPUT_NAME: batch},
                    )
                except Exception as cpu_exc:
                    raise PitchDetectionError(
                        f"CPU 回退推理仍失败: {type(cpu_exc).__name__}: {cpu_exc}"
                    ) from cpu_exc
            else:
                hint = "（CUDA 显存不足时请改用 CPU 或更小批次）" if using_cuda else ""
                raise PitchDetectionError(
                    f"Basic Pitch ONNX 推理失败{hint}: {type(exc).__name__}: {exc}"
                ) from exc
        # Model.run was given onset first, note second.
        onset, note = values
        onset = np.asarray(onset, dtype=np.float32)
        note = np.asarray(note, dtype=np.float32)
        if onset.ndim != 3 or note.ndim != 3:
            raise PitchDetectionError("Basic Pitch ONNX 返回了非预期的激活张量维度")
        if onset.shape[-1] != MIDI_PITCH_COUNT or note.shape[-1] != MIDI_PITCH_COUNT:
            raise PitchDetectionError(
                f"Basic Pitch ONNX 激活维度不符: onset={onset.shape}, note={note.shape}"
            )
        if not np.isfinite(onset).all() or not np.isfinite(note).all():
            raise PitchDetectionError("Basic Pitch ONNX 输出含 NaN/Inf")
        return onset, note

    @property
    def provider_selection(self) -> ProviderSelection:
        return ProviderSelection(
            requested_device=self._device_request,
            available=list(self._available),
            used=list(self._providers_used),
            fallback=self._fallback,
            warning="; ".join(self._warnings),
        )

    def infer(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        progress: Callable[[float, str], None] | None = None,
        compute_harmonic_energy: bool = True,
    ) -> PitchAnalysis:
        signal = np.asarray(samples, dtype=np.float32)
        if sample_rate != BP_SAMPLE_RATE:
            raise PitchDetectionError(
                f"Basic Pitch 需要 {BP_SAMPLE_RATE} Hz 音频，得到 {sample_rate} Hz"
            )
        if signal.ndim != 1 or len(signal) < BP_FFT_HOP:
            raise PitchDetectionError("Basic Pitch 需要单声道一维音频且长度至少 256 采样")
        padded = np.pad(signal, (BP_OVERLAP_SAMPLES // 2, 0))
        hop_size = BP_AUDIO_N_SAMPLES - BP_OVERLAP_SAMPLES
        starts = list(range(0, len(padded), hop_size))
        if not starts:
            raise PitchDetectionError("没有可推理的音频窗口")
        # A model frame is exactly one 256-sample hop on the true audio grid.
        # Using integer 86 fps here would accumulate ~45 ms error per minute.
        n_frames_target = int(math.ceil(len(signal) / BP_FFT_HOP))
        note_sum = np.zeros((n_frames_target, MIDI_PITCH_COUNT), dtype=np.float32)
        onset_sum = np.zeros_like(note_sum)
        counts = np.zeros(n_frames_target, dtype=np.float32)
        trim = BP_OVERLAP_FRAMES // 2
        n_batches = int(math.ceil(len(starts) / self._batch_size))
        for batch_index in range(n_batches):
            batch_starts = starts[
                batch_index * self._batch_size : (batch_index + 1) * self._batch_size
            ]
            windows = np.zeros(
                (len(batch_starts), BP_AUDIO_N_SAMPLES), dtype=np.float32
            )
            for row, start in enumerate(batch_starts):
                window = padded[start : start + BP_AUDIO_N_SAMPLES]
                windows[row, : len(window)] = window
            batch = windows[:, :, None]
            onset_batch, note_batch = self._run_onnx(batch)
            for row, start in enumerate(batch_starts):
                trimmed_note = note_batch[row, trim:-trim, :]
                trimmed_onset = onset_batch[row, trim:-trim, :]
                indices, lower, upper, fraction = _aligned_window_frames(
                    start, n_frames_target, trimmed_frames=trimmed_note.shape[0]
                )
                if len(indices):
                    weights = fraction[:, None]
                    note_values = (
                        trimmed_note[lower] * (1.0 - weights)
                        + trimmed_note[upper] * weights
                    )
                    onset_values = (
                        trimmed_onset[lower] * (1.0 - weights)
                        + trimmed_onset[upper] * weights
                    )
                    note_sum[indices] += note_values
                    onset_sum[indices] += onset_values
                    counts[indices] += 1.0
            if progress is not None:
                progress(
                    (batch_index + 1) / n_batches,
                    f"Basic Pitch ONNX 窗口 {batch_index + 1}/{n_batches}",
                )
        covered = counts > 0
        note_activations = np.zeros_like(note_sum)
        onset_activations = np.zeros_like(onset_sum)
        note_activations[covered] = note_sum[covered] / counts[covered, None]
        onset_activations[covered] = onset_sum[covered] / counts[covered, None]
        times = (
            np.arange(n_frames_target, dtype=np.float64) * BP_FFT_HOP / BP_SAMPLE_RATE
        )
        fundamental_energy = None
        if compute_harmonic_energy:
            try:
                fundamental_energy = compute_cqt_pitch_energy(
                    signal,
                    sample_rate,
                    times,
                    hop_length=BP_FFT_HOP,
                )
            except Exception as exc:
                # Harmonic energy is used only to diagnose overtones. A failed
                # CQT should not discard valid neural notes, but it must be
                # surfaced in diagnostics rather than silently swallowed.
                self._warnings.append(
                    f"用于泛音核验的 CQT 计算失败（音符未被删除）: {type(exc).__name__}: {exc}"
                )
        metadata: dict[str, Any] = {
            "algorithm": "Spotify Basic Pitch NMP ONNX (chunked, averaged overlap)",
            "model_path": str(self.model_path),
            "model_version": BASIC_PITCH_ONNX.model_version,
            "window_samples": BP_AUDIO_N_SAMPLES,
            "window_frames": BP_ANNOT_N_FRAMES,
            "overlap_frames": BP_OVERLAP_FRAMES,
            "windows": len(starts),
            "window_hop_samples": hop_size,
            "uncovered_frames": int(np.sum(~covered)),
            "providers": self.provider_selection.to_dict(),
            "warnings": list(self._warnings),
            "note": (
                "NMP 为多音高模型，但其官方训练/评估重点是单乐器音色；"
                "复杂混音仍需人工复核。"
            ),
        }
        return PitchAnalysis(
            backend=self.name,
            times=times,
            note_activations=note_activations,
            onset_activations=onset_activations,
            metadata=metadata,
            fundamental_energy=fundamental_energy,
        )


class DspHarmonicBackend:
    """Dependency-light polyphonic DSP fallback using CQT and KL-NMF."""

    name = "dsp_harmonic_cqt_nmf"

    def __init__(
        self,
        *,
        hop_length: int = 512,
        iterations: int = 32,
        block_frames: int = 256,
        harmonics: int = 6,
        sparsity: float = 0.02,
    ):
        self.hop_length = int(hop_length)
        self.iterations = int(iterations)
        self.block_frames = int(block_frames)
        self.harmonics = int(harmonics)
        self.sparsity = float(sparsity)

    def infer(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        progress: Callable[[float, str], None] | None = None,
        compute_harmonic_energy: bool = True,
    ) -> PitchAnalysis:
        signal = np.asarray(samples, dtype=np.float32)
        if signal.ndim != 1:
            raise PitchDetectionError("DSP 后端需要单声道一维音频")

        def _progress(fraction: float) -> None:
            if progress is not None:
                progress(fraction, f"CQT + 谐波 KL-NMF {fraction * 100:.0f}%")

        try:
            times, activations, onsets, fundamental = analyze_cqt_harmonic(
                signal,
                int(sample_rate),
                hop_length=self.hop_length,
                iterations=self.iterations,
                block_frames=self.block_frames,
                harmonics=self.harmonics,
                sparsity=self.sparsity,
                progress=_progress,
            )
        except PitchDetectionError:
            raise
        except Exception as exc:
            raise PitchDetectionError(
                f"DSP 多音高分析失败: {type(exc).__name__}: {exc}"
            ) from exc
        return PitchAnalysis(
            backend=self.name,
            times=times,
            note_activations=activations,
            onset_activations=onsets,
            metadata={
                "algorithm": "CQT + fixed harmonic dictionary KL-NMF with L1 sparsity",
                "hop_length": self.hop_length,
                "sample_rate": int(sample_rate),
                "iterations": self.iterations,
                "block_frames": self.block_frames,
                "harmonics": self.harmonics,
                "sparsity": self.sparsity,
                "pitch_activation_shape": list(activations.shape),
                "note": (
                    "传统谐波 NMF 的多音高能力不依赖单音 f0 跟踪，但对复杂混音、"
                    "打击乐和强失谐的精度低于神经网络模式；用作快速/离线回退。"
                ),
            },
            fundamental_energy=fundamental if compute_harmonic_energy else None,
        )


def create_pitch_backend(
    config: TranscriptionConfig,
    model_manager: ModelManager | None = None,
    *,
    download_progress: Callable[[DownloadProgress], None] | None = None,
) -> BasicPitchONNXBackend | DspHarmonicBackend:
    """Create the backend requested by ``config.mode``.

    Model download happens here, on first use only.  Errors propagate as typed
    errors after a bounded number of attempts.
    """
    if config.mode is RecognitionMode.FAST:
        return DspHarmonicBackend()
    if config.mode is not RecognitionMode.HIGH_ACCURACY:
        raise PitchDetectionError(f"未知识别模式: {config.mode!r}")
    manager = model_manager or ModelManager(
        config.model_directory(),
        default_download_timeout_s=config.download_timeout_s,
    )
    try:
        if config.ensure_model:
            model_path = manager.ensure_model(
                BASIC_PITCH_ONNX.id,
                progress=download_progress,
                timeout_s=config.download_timeout_s,
            )
        else:
            status = manager.verify(BASIC_PITCH_ONNX.id)
            if not status.valid:
                raise PitchDetectionError(
                    f"模型缓存不可用且 ensure_model=False: {status.reason} ({status.path})"
                )
            model_path = Path(status.path)
    except PitchDetectionError:
        raise
    except Exception as exc:
        raise PitchDetectionError(
            f"无法准备 Basic Pitch 模型: {type(exc).__name__}: {exc}"
        ) from exc
    return BasicPitchONNXBackend(
        model_path, device=config.device, batch_size=config.batch_size
    )
