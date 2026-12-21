"""Optional harmonic/percussive decomposition.

This module does *not* claim to separate instruments or singers.  It uses
HPSS to give pitch and onset analysis different views of the same recording.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .errors import PreprocessingError


@dataclass
class SeparationResult:
    harmonic: np.ndarray
    percussive: np.ndarray | None
    used: bool
    method: str
    warning: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "used": self.used,
            "method": self.method,
            "warning": self.warning,
            **self.metadata,
        }


def separate_hpss(
    samples: np.ndarray,
    sample_rate: int,
    *,
    enabled: bool = True,
    kernel_size: int = 31,
    margin: tuple[float, float] = (1.0, 1.0),
) -> SeparationResult:
    """Split a signal into sustained harmonic and transient percussive views."""
    source = np.asarray(samples, dtype=np.float32)
    if source.ndim != 1:
        raise PreprocessingError("HPSS 需要单声道一维音频")
    if not enabled:
        return SeparationResult(
            harmonic=source,
            percussive=None,
            used=False,
            method="none",
            metadata={"note": "基础模式：未启用 HPSS"},
        )
    if len(source) < 2048:
        raise PreprocessingError("音频过短，无法执行 HPSS（至少 2048 个采样）")
    try:
        import librosa

        harmonic, percussive = librosa.effects.hpss(
            source,
            kernel_size=int(kernel_size),
            margin=float(margin[0]) if margin[0] == margin[1] else margin,
        )
        harmonic = np.asarray(harmonic, dtype=np.float32)
        percussive = np.asarray(percussive, dtype=np.float32)
        if harmonic.shape != source.shape or percussive.shape != source.shape:
            raise PreprocessingError("HPSS 输出形状与输入不一致")
        energy = float(np.sum(source.astype(np.float64) ** 2))
        h_energy = float(np.sum(harmonic.astype(np.float64) ** 2))
        p_energy = float(np.sum(percussive.astype(np.float64) ** 2))
        return SeparationResult(
            harmonic=harmonic,
            percussive=percussive,
            used=True,
            method="librosa.effects.hpss",
            warning=(
                "HPSS 仅分离谐波/瞬态成分，不是乐器或人声声源分离；"
                "声部归属仍基于统计推断，必须视为不确定。"
            ),
            metadata={
                "kernel_size": int(kernel_size),
                "margin": list(margin),
                "harm_energy_ratio": round(h_energy / energy, 5) if energy else 0.0,
                "perc_energy_ratio": round(p_energy / energy, 5) if energy else 0.0,
                "sample_rate": int(sample_rate),
            },
        )
    except PreprocessingError:
        raise
    except Exception as exc:
        raise PreprocessingError(f"HPSS 分解失败: {type(exc).__name__}: {exc}") from exc
