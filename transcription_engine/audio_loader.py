"""Audio file decoding with explicit error handling and optional FFmpeg fallback."""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .errors import AudioLoadError


@dataclass
class AudioData:
    """Decoded audio in a float32 array.

    For normal pipeline use ``samples`` is mono and one-dimensional.  The loader
    can also return multi-channel data when ``mono=False`` for inspection.
    """

    path: str
    samples: np.ndarray
    sample_rate: int
    original_sample_rate: int
    original_channels: int
    source_format: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.samples = np.asarray(self.samples, dtype=np.float32)
        if self.samples.ndim not in (1, 2):
            raise ValueError("samples must be a 1-D or 2-D array")
        if len(self.samples) == 0:
            raise ValueError("samples must not be empty")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if not np.isfinite(self.samples).all():
            raise ValueError("samples contain NaN or infinity")

    @property
    def duration_s(self) -> float:
        return float(len(self.samples) / self.sample_rate)

    @property
    def channels(self) -> int:
        return 1 if self.samples.ndim == 1 else int(self.samples.shape[1])

    def to_mono(self) -> "AudioData":
        if self.samples.ndim == 1:
            return self
        return AudioData(
            path=self.path,
            samples=self.samples.mean(axis=1, dtype=np.float32),
            sample_rate=self.sample_rate,
            original_sample_rate=self.original_sample_rate,
            original_channels=self.original_channels,
            source_format=self.source_format,
            metadata=dict(self.metadata, downmixed_from_channels=self.channels),
        )


def _decode_with_ffmpeg(
    path: Path, target_sr: int | None, max_seconds: float | None, timeout_s: float
) -> tuple[np.ndarray, int]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise AudioLoadError(
            f"libsndfile 无法解码 {path.name}，且 PATH 中找不到 ffmpeg。"
            "请安装 FFmpeg 或转为 WAV/FLAC 后再试。"
        )
    sr = int(target_sr or 44100)
    command = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
    ]
    if max_seconds is not None:
        command.extend(["-t", f"{float(max_seconds):.6f}"])
    command.append("pipe:1")
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioLoadError(f"FFmpeg 解码超过 {timeout_s:g}s 超时: {path}") from exc
    except OSError as exc:
        raise AudioLoadError(f"无法启动 FFmpeg: {exc}") from exc
    if result.returncode != 0:
        diagnostic = result.stderr.decode("utf-8", errors="replace")[-1500:]
        raise AudioLoadError(
            f"FFmpeg 解码失败（退出码 {result.returncode}）: {path}\n{diagnostic}"
        )
    raw = np.frombuffer(result.stdout, dtype="<f4")
    if raw.size == 0:
        raise AudioLoadError(f"FFmpeg 输出为空，无法解码: {path}")
    return raw.astype(np.float32, copy=False), sr


def _resample(samples: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    if source_sr == target_sr:
        return samples.astype(np.float32, copy=False)
    if samples.shape[0] == 0:
        return samples.astype(np.float32)
    factor = gcd(int(source_sr), int(target_sr))
    up, down = int(target_sr) // factor, int(source_sr) // factor
    resampled = resample_poly(samples, up, down, axis=0)
    return np.asarray(resampled, dtype=np.float32)


def load_audio(
    path: str | Path,
    *,
    target_sample_rate: int | None = None,
    mono: bool = True,
    max_seconds: float | None = None,
    ffmpeg_timeout_s: float = 120.0,
) -> AudioData:
    """Load an audio file without hiding codec or format failures.

    SoundFile is preferred.  If it cannot decode the container, FFmpeg is used
    when available.  The returned timestamp zero is always the beginning of the
    supplied file: no leading silence is removed here.
    """

    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise AudioLoadError(f"音频文件不存在: {path}")
    if max_seconds is not None and max_seconds <= 0:
        raise AudioLoadError("max_seconds must be positive")
    if target_sample_rate is not None and target_sample_rate <= 0:
        raise AudioLoadError("target_sample_rate must be positive")

    metadata: dict[str, Any] = {}
    try:
        info = sf.info(str(path))
        original_sr = int(info.samplerate)
        original_channels = int(info.channels)
        format_name = info.format
        frames = info.frames
        if max_seconds is not None:
            frames = min(frames, int(math.ceil(float(max_seconds) * original_sr)))
        data, sr = sf.read(
            str(path),
            frames=frames if frames > 0 else -1,
            dtype="float32",
            always_2d=True,
        )
        if sr <= 0 or data.size == 0:
            raise AudioLoadError(f"音频没有可解码的采样: {path}")
        if data.shape[1] > original_channels:
            raise AudioLoadError(f"音频通道数异常: {data.shape[1]} > {original_channels}")
        metadata["codec"] = "libsndfile"
        source_format = format_name
        if frames < info.frames:
            metadata["truncated_to_seconds"] = round(float(frames) / original_sr, 6)
    except Exception as sf_exc:
        if isinstance(sf_exc, AudioLoadError):
            raise
        try:
            data, sr = _decode_with_ffmpeg(
                path, target_sample_rate, max_seconds, float(ffmpeg_timeout_s)
            )
        except AudioLoadError as ffmpeg_exc:
            raise AudioLoadError(
                f"无法解码音频 {path.name}: {sf_exc}; FFmpeg 回退也失败: {ffmpeg_exc}"
            ) from ffmpeg_exc
        original_sr = int(sr)
        original_channels = 1 if data.ndim == 1 else int(data.shape[1])
        source_format = path.suffix.lower().lstrip(".") or "ffmpeg"
        metadata["codec"] = "ffmpeg"
        metadata["libsndfile_error"] = f"{type(sf_exc).__name__}: {sf_exc}"
        data = data[:, None]

    before_channels = int(data.shape[1])
    if before_channels > 1 and mono:
        data = data.mean(axis=1, dtype=np.float32)
        metadata["downmixed"] = True
    elif before_channels == 1:
        data = data[:, 0]
    elif before_channels > 1:
        metadata["downmixed"] = False
        data = data.astype(np.float32, copy=False)
    else:
        raise AudioLoadError(f"音频没有通道: {path}")
    if data.size == 0:
        raise AudioLoadError(f"音频为空: {path}")
    if not np.isfinite(data).all():
        raise AudioLoadError(f"音频含 NaN/Inf: {path}")

    sr = int(sr)
    if target_sample_rate is not None:
        data = _resample(data, sr, int(target_sample_rate))
        sr = int(target_sample_rate)
        metadata["resampled_to"] = sr
    return AudioData(
        path=str(path),
        samples=np.asarray(data, dtype=np.float32),
        sample_rate=sr,
        original_sample_rate=int(original_sr),
        original_channels=int(original_channels),
        source_format=str(source_format),
        metadata=metadata,
    )
