from __future__ import annotations

import hashlib
import threading
import time
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from transcription_engine.errors import (
    ModelDownloadError,
    ModelNotFoundError,
)
from transcription_engine.model_manager import (
    ModelManager,
    ModelSpec,
    register_model,
)


class _RangeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, _format, *_args):
        return

    def do_GET(self):
        server = self.server
        if float(server.delay_s) > 0:
            time.sleep(float(server.delay_s))
        payload: bytes = server.payload
        range_header = self.headers.get("Range")
        if range_header:
            server.range_requests.append(range_header)
        if range_header and not server.ignore_range:
            try:
                start = int(range_header.split("=", 1)[1].split("-", 1)[0])
            except (ValueError, IndexError):
                self.send_error(400)
                return
            if start >= len(payload):
                self.send_response(416)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = payload[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
        else:
            body = payload
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        try:
            interval = float(getattr(server, "trickle_interval_s", 0.0))
            if interval > 0:
                for byte in body:
                    self.wfile.write(bytes((byte,)))
                    self.wfile.flush()
                    time.sleep(interval)
            else:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return


@contextmanager
def http_model_server(
    payload: bytes,
    *,
    delay_s: float = 0.0,
    ignore_range: bool = False,
    trickle_interval_s: float = 0.0,
):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    server.payload = payload
    server.delay_s = delay_s
    server.ignore_range = ignore_range
    server.trickle_interval_s = trickle_interval_s
    server.range_requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_address[1]}/model.bin"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def _spec(model_id: str, url: str, payload: bytes, *, sha256: str | None = None) -> ModelSpec:
    spec = ModelSpec(
        id=model_id,
        display_name="test model",
        filename="model.bin",
        urls=(url,),
        size_bytes=len(payload),
        sha256=sha256 or hashlib.sha256(payload).hexdigest(),
        license="MIT",
        license_url="https://example.invalid/license",
        homepage="https://example.invalid/model",
        description="test",
        backend="test",
        model_version="1",
    )
    register_model(spec)
    return spec


def test_download_progress_verify_and_no_repeat_network(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    payload = bytes(range(251)) * 600
    model_id = f"test-{uuid.uuid4().hex}"
    events = []
    with http_model_server(payload) as (server, url):
        _spec(model_id, url, payload)
        manager = ModelManager(tmp_path)
        path = manager.ensure_model(
            model_id, timeout_s=10, progress=events.append
        )
        assert path.is_file()
        assert path.read_bytes() == payload
        assert manager.verify(model_id).valid
        assert events
        assert events[-1].percent == pytest.approx(100.0, abs=0.01)
        assert [item.percent for item in events] == sorted(item.percent for item in events)
        hits = len(server.range_requests)
        # A second call is served by the verified cache and performs no HTTP.
        assert manager.ensure_model(model_id, timeout_s=10) == path
        assert len(server.range_requests) == hits


def test_resume_uses_range_header_and_reports_resumed_offset(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    payload = b"abcdefghij" * 20_000
    model_id = f"test-{uuid.uuid4().hex}"
    events = []
    with http_model_server(payload) as (server, url):
        _spec(model_id, url, payload)
        manager = ModelManager(tmp_path)
        path = manager.path_for(model_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(payload[:12_345])
        result = manager.ensure_model(model_id, timeout_s=10, progress=events.append)
        assert result.read_bytes() == payload
        assert server.range_requests == ["bytes=12345-"]
        assert events[0].resumed_from == 12_345
        assert not part.exists()


def test_range_ignored_by_server_restarts_from_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    payload = b"0123456789abcdef" * 4000
    model_id = f"test-{uuid.uuid4().hex}"
    with http_model_server(payload, ignore_range=True) as (server, url):
        _spec(model_id, url, payload)
        manager = ModelManager(tmp_path)
        path = manager.path_for(model_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_name(path.name + ".part").write_bytes(payload[:1000])
        result = manager.ensure_model(model_id, timeout_s=10)
        assert result.read_bytes() == payload
        assert server.range_requests == ["bytes=1000-"]


def test_bad_sha_is_rejected_and_not_published(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    payload = b"bad-integrity" * 2000
    model_id = f"test-{uuid.uuid4().hex}"
    with http_model_server(payload) as (_server, url):
        _spec(model_id, url, payload, sha256="0" * 64)
        manager = ModelManager(tmp_path)
        with pytest.raises(ModelDownloadError):
            manager.ensure_model(model_id, timeout_s=10)
        assert not manager.path_for(model_id).exists()
        assert not manager.path_for(model_id).with_name("model.bin.part").exists()
        assert not manager.verify(model_id).valid


def test_corrupt_cache_reports_sha_and_unknown_id_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    payload = b"valid-bytes" * 1000
    model_id = f"test-{uuid.uuid4().hex}"
    with http_model_server(payload) as (_server, url):
        _spec(model_id, url, payload)
        manager = ModelManager(tmp_path)
        manager.ensure_model(model_id, timeout_s=10)
        manager.path_for(model_id).write_bytes(b"X" * len(payload))
        status = manager.verify(model_id)
        assert status.exists and status.size_bytes == len(payload)
        assert status.sha256_ok is False
        assert not status.valid
        # A corrupt complete file is quarantined and re-downloaded.
        manager.ensure_model(model_id, timeout_s=10)
        assert manager.verify(model_id).valid
        assert manager.path_for(model_id).with_name("model.bin.invalid").exists()
    with pytest.raises(ModelNotFoundError):
        manager.verify("not-registered-model")


def test_timeout_is_bounded_and_clear(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    payload = b"slow" * 2000
    model_id = f"test-{uuid.uuid4().hex}"
    with http_model_server(payload, delay_s=0.5) as (_server, url):
        _spec(model_id, url, payload)
        manager = ModelManager(tmp_path)
        started = time.perf_counter()
        with pytest.raises(ModelDownloadError) as info:
            manager.ensure_model(model_id, timeout_s=0.15)
        elapsed = time.perf_counter() - started
        assert elapsed < 3.0
        assert "超时" in str(info.value)
        assert not manager.path_for(model_id).exists()


def test_slow_body_trickle_cannot_bypass_total_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    payload = b"T" * 256
    model_id = f"test-{uuid.uuid4().hex}"
    with http_model_server(payload, trickle_interval_s=0.05) as (_server, url):
        _spec(model_id, url, payload)
        manager = ModelManager(tmp_path)
        started = time.perf_counter()
        with pytest.raises(ModelDownloadError) as info:
            manager.ensure_model(model_id, timeout_s=0.25)
        elapsed = time.perf_counter() - started
        assert elapsed < 2.0
        assert "超时" in str(info.value)
        assert not manager.path_for(model_id).exists()
        # Partial bytes are retained for Range-resume by a later invocation.
        partial = manager.path_for(model_id).with_name("model.bin.part")
        assert partial.is_file()
        assert 0 < partial.stat().st_size < len(payload)
