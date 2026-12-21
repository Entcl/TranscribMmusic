"""Model registry, cache verification and bounded resumable downloads."""

from __future__ import annotations

import hashlib
import os
import shutil
import socket
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from .errors import ModelDownloadError, ModelIntegrityError, ModelNotFoundError

BASIC_PITCH_REVISION = "v0.4.0"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display_name: str
    filename: str
    urls: tuple[str, ...]
    size_bytes: int
    sha256: str | None
    license: str
    license_url: str
    homepage: str
    description: str
    backend: str
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


BASIC_PITCH_ONNX = ModelSpec(
    id="basic_pitch_icassp2022_onnx",
    display_name="Basic Pitch (ICASSP 2022) · ONNX",
    filename="nmp.onnx",
    urls=(
        "https://raw.githubusercontent.com/spotify/basic-pitch/"
        f"{BASIC_PITCH_REVISION}/basic_pitch/saved_models/icassp_2022/nmp.onnx",
        "https://cdn.jsdelivr.net/gh/spotify/basic-pitch@"
        f"{BASIC_PITCH_REVISION}/basic_pitch/saved_models/icassp_2022/nmp.onnx",
    ),
    size_bytes=230_444,
    sha256="2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec",
    license="Apache-2.0",
    license_url="https://github.com/spotify/basic-pitch/blob/main/LICENSE",
    homepage="https://github.com/spotify/basic-pitch",
    description=(
        "Spotify Basic Pitch 0.4.0 的 NMP ONNX 权重。允许同时输出多个音高，"
        "但官方建议单乐器混音效果最佳；不能把单音 CREPE/pYIN 输出当作多音高结果。"
    ),
    backend="basic_pitch_onnx",
    model_version="0.4.0",
)

MODEL_REGISTRY: dict[str, ModelSpec] = {BASIC_PITCH_ONNX.id: BASIC_PITCH_ONNX}


def register_model(spec: ModelSpec) -> None:
    if not spec.id:
        raise ValueError("model id must not be empty")
    if spec.size_bytes <= 0:
        raise ValueError("size_bytes must be positive")
    if spec.sha256 is not None:
        digest = spec.sha256.lower()
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError("sha256 must be 64 lowercase hexadecimal characters")
    MODEL_REGISTRY[spec.id] = spec


@dataclass
class DownloadProgress:
    model_id: str
    url: str
    bytes_downloaded: int
    total_bytes: int
    percent: float
    resumed_from: int
    speed_bps: float
    eta_s: float | None
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["percent"] = round(float(self.percent), 3)
        return payload


@dataclass
class ModelStatus:
    model_id: str
    path: str
    exists: bool
    size_bytes: int | None
    expected_size: int
    sha256_ok: bool | None
    valid: bool
    reason: str
    spec: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DownloadCallback = Callable[[DownloadProgress], None]


class ModelManager:
    """Manage all model artifacts under one cache root.

    The ONNX model is small, but every download is still streamed to disk,
    resumes from bytes already present, checks size + SHA256 and has an overall
    deadline.  A valid cached artifact never triggers network access.
    """

    CHUNK_SIZE = 64 * 1024
    DEFAULT_DOWNLOAD_TIMEOUT_S = 900.0

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        default_download_timeout_s: float = DEFAULT_DOWNLOAD_TIMEOUT_S,
    ):
        self.root = Path(root or default_model_root()).expanduser().resolve()
        self.default_download_timeout_s = float(default_download_timeout_s)

    def spec(self, model_id: str) -> ModelSpec:
        try:
            return MODEL_REGISTRY[model_id]
        except KeyError as exc:
            raise ModelNotFoundError(
                f"未注册模型 {model_id!r}；可用模型: {', '.join(MODEL_REGISTRY)}"
            ) from exc

    def path_for(self, model_id: str) -> Path:
        spec = self.spec(model_id)
        return self.root / spec.id / spec.filename

    def verify(self, model_id: str) -> ModelStatus:
        spec = self.spec(model_id)
        path = self.path_for(model_id)
        if not path.is_file():
            return ModelStatus(
                model_id=model_id,
                path=str(path),
                exists=False,
                size_bytes=None,
                expected_size=spec.size_bytes,
                sha256_ok=None,
                valid=False,
                reason="模型文件不存在",
                spec=spec.to_dict(),
            )
        size = path.stat().st_size
        if size != spec.size_bytes:
            return ModelStatus(
                model_id=model_id,
                path=str(path),
                exists=True,
                size_bytes=size,
                expected_size=spec.size_bytes,
                sha256_ok=None,
                valid=False,
                reason=f"文件大小不符: {size:,} != {spec.size_bytes:,} bytes",
                spec=spec.to_dict(),
            )
        digest = sha256_file(path)
        sha_ok = None if spec.sha256 is None else hmac_compare(digest, spec.sha256)
        if sha_ok is False:
            return ModelStatus(
                model_id=model_id,
                path=str(path),
                exists=True,
                size_bytes=size,
                expected_size=spec.size_bytes,
                sha256_ok=False,
                valid=False,
                reason=f"SHA256 不符: {digest} != {spec.sha256}",
                spec=spec.to_dict(),
            )
        return ModelStatus(
            model_id=model_id,
            path=str(path),
            exists=True,
            size_bytes=size,
            expected_size=spec.size_bytes,
            sha256_ok=sha_ok,
            valid=True,
            reason="大小与 SHA256 校验通过" if sha_ok else "大小校验通过（未登记 SHA256）",
            spec=spec.to_dict(),
        )

    def ensure_model(
        self,
        model_id: str,
        *,
        progress: DownloadCallback | None = None,
        timeout_s: float | None = None,
        allow_download: bool = True,
    ) -> Path:
        spec = self.spec(model_id)
        status = self.verify(model_id)
        if status.valid:
            return Path(status.path)
        if not allow_download:
            error_type = ModelIntegrityError if status.exists else ModelDownloadError
            raise error_type(f"{spec.display_name} 不可用，且已禁止下载: {status.reason}")
        timeout = self.default_download_timeout_s if timeout_s is None else float(timeout_s)
        if timeout <= 0:
            raise ModelDownloadError("模型下载总超时必须为正数")
        path = self.path_for(model_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            # A complete but corrupt file cannot be resumed. Keep a copy for
            # diagnosis only when it has the expected size.
            if path.stat().st_size == spec.size_bytes:
                invalid = path.with_name(path.name + ".invalid")
                try:
                    path.replace(invalid)
                except OSError:
                    path.unlink()
        part = path.with_name(path.name + ".part")
        if part.exists() and part.stat().st_size > spec.size_bytes:
            part.unlink()
        deadline = time.monotonic() + timeout
        errors: list[str] = []
        max_rounds = 2
        for round_index in range(max_rounds):
            if time.monotonic() >= deadline:
                break
            for url in spec.urls:
                if time.monotonic() >= deadline:
                    break
                try:
                    self._download_from_url(
                        spec, url, part, deadline, progress, round_index
                    )
                except ModelIntegrityError as exc:
                    # A mirror served wrong bytes: discard the part and let a
                    # later mirror try from scratch.
                    errors.append(f"{url}: {exc}")
                    part.unlink(missing_ok=True)
                    continue
                except ModelDownloadError as exc:
                    errors.append(f"{url}: {exc}")
                    continue
                except (OSError, urllib.error.URLError, socket.timeout) as exc:
                    errors.append(f"{url}: {type(exc).__name__}: {exc}")
                    continue
                if not part.is_file() or part.stat().st_size != spec.size_bytes:
                    errors.append(
                        f"{url}: 下载结束但文件不完整 "
                        f"({part.stat().st_size if part.exists() else 0:,}/{spec.size_bytes:,})"
                    )
                    continue
                digest = sha256_file(part)
                if spec.sha256 is not None and not hmac_compare(digest, spec.sha256):
                    errors.append(f"{url}: SHA256 不符 {digest}")
                    part.unlink(missing_ok=True)
                    continue
                os.replace(part, path)
                verified = self.verify(model_id)
                if not verified.valid:
                    raise ModelIntegrityError(verified.reason)
                return path
        if time.monotonic() >= deadline:
            partial = part.stat().st_size if part.exists() else 0
            raise ModelDownloadError(
                f"模型下载超过总超时 {timeout:g}s；已保留 {partial:,} 字节供下次断点续传。"
                + (" 详情: " + " | ".join(errors[-3:]) if errors else "")
            )
        raise ModelDownloadError(
            "模型下载失败（已做有限重试）。"
            + (" 详情: " + " | ".join(errors[-4:]) if errors else "")
        )

    def _download_from_url(
        self,
        spec: ModelSpec,
        url: str,
        part: Path,
        deadline: float,
        callback: DownloadCallback | None,
        round_index: int,
    ) -> None:
        existing = part.stat().st_size if part.exists() else 0
        if existing > spec.size_bytes:
            part.unlink(missing_ok=True)
            existing = 0
        if existing == spec.size_bytes:
            # Let the caller hash and finalise an already complete part.
            return
        headers = {
            "User-Agent": "TranscribMmusic-transcription-engine/2.0",
            "Accept-Encoding": "identity",
        }
        if existing:
            headers["Range"] = f"bytes={existing}-"
        request = urllib.request.Request(url, headers=headers)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ModelDownloadError("下载总超时")
        # Bound each blocking socket operation to <=5 s.  A server can otherwise
        # trickle one byte just under a 30 s socket timeout forever; the loop
        # deadline below is only useful if a read returns promptly.
        timeout = max(0.1, min(5.0, remaining))
        try:
            response = urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and existing:
                raise ModelDownloadError(
                    f"服务器拒绝 Range（416），已有 {existing:,} 字节"
                ) from exc
            raise ModelDownloadError(f"HTTP {exc.code}: {exc.reason}") from exc
        with response:
            status = int(getattr(response, "status", response.getcode()))
            if existing and status != 206:
                # Server ignored Range. We must overwrite rather than append.
                existing = 0
                mode = "wb"
            else:
                mode = "ab" if existing else "wb"
            if status == 206:
                content_range = response.headers.get("Content-Range", "")
                if content_range and not content_range.startswith(f"bytes {existing}-"):
                    raise ModelDownloadError(
                        f"服务器返回意外的 Content-Range: {content_range!r}"
                    )
            started_at = time.monotonic()
            downloaded = existing
            try:
                handle = part.open(mode)
            except OSError as exc:
                raise ModelDownloadError(f"无法打开下载临时文件 {part}: {exc}") from exc
            with handle:
                if existing:
                    handle.seek(0, os.SEEK_END)
                read_piece = getattr(response, "read1", response.read)
                while True:
                    if time.monotonic() >= deadline:
                        raise ModelDownloadError(
                            f"下载超过总超时；已保留 {downloaded:,} 字节"
                        )
                    try:
                        # read1 returns as soon as some bytes are available; a
                        # buffered read(64 KiB) could wait for a slow-trickle
                        # server long past the total deadline.
                        chunk = read_piece(self.CHUNK_SIZE)
                    except (socket.timeout, TimeoutError, OSError) as exc:
                        raise ModelDownloadError(
                            f"读取下载流失败（已保留 {downloaded:,} 字节）: {exc}"
                        ) from exc
                    if not chunk:
                        break
                    handle.write(chunk)
                    handle.flush()
                    downloaded += len(chunk)
                    if time.monotonic() >= deadline:
                        raise ModelDownloadError(
                            f"下载超过总超时；已保留 {downloaded:,} 字节"
                        )
                    if downloaded > spec.size_bytes:
                        raise ModelIntegrityError(
                            f"下载字节数超过预期 {spec.size_bytes:,}: {downloaded:,}"
                        )
                    elapsed = max(1e-6, time.monotonic() - started_at)
                    speed = (downloaded - existing) / elapsed
                    eta = (
                        max(0.0, (spec.size_bytes - downloaded) / speed)
                        if speed > 0
                        else None
                    )
                    if callback is not None:
                        callback(
                            DownloadProgress(
                                model_id=spec.id,
                                url=url,
                                bytes_downloaded=downloaded,
                                total_bytes=spec.size_bytes,
                                percent=100.0 * downloaded / spec.size_bytes,
                                resumed_from=existing,
                                speed_bps=speed,
                                eta_s=eta,
                                message=(
                                    f"下载 {spec.display_name}: "
                                    f"{downloaded / 1024:.1f}/{spec.size_bytes / 1024:.1f} KiB"
                                    + (f"（从 {existing:,} 字节续传）" if existing else "")
                                ),
                            )
                        )

    def list_status(self) -> list[ModelStatus]:
        return [self.verify(model_id) for model_id in MODEL_REGISTRY]

    def remove_model(self, model_id: str) -> bool:
        path = self.path_for(model_id)
        removed = False
        for candidate in (
            path,
            path.with_name(path.name + ".part"),
            path.with_name(path.name + ".invalid"),
        ):
            if candidate.exists():
                candidate.unlink()
                removed = True
        return removed


def default_model_root() -> Path:
    override = os.environ.get("TRANSCRIPTION_MODEL_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return (Path(__file__).resolve().parent.parent / "models").resolve()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hmac_compare(left: str, right: str) -> bool:
    """Constant-time comparison for already-public model digests."""
    import hmac

    return hmac.compare_digest(left.lower(), right.lower())


def copy_model_bytes(source: str | Path, manager: ModelManager, model_id: str) -> Path:
    """Seed a cache from a trusted local file (used only by explicit tooling)."""
    spec = manager.spec(model_id)
    destination = manager.path_for(model_id)
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    shutil.copyfile(source, part)
    if part.stat().st_size != spec.size_bytes:
        part.unlink(missing_ok=True)
        raise ModelIntegrityError("seed file has unexpected size")
    digest = sha256_file(part)
    if spec.sha256 and not hmac_compare(digest, spec.sha256):
        part.unlink(missing_ok=True)
        raise ModelIntegrityError("seed file has unexpected SHA256")
    os.replace(part, destination)
    return destination
