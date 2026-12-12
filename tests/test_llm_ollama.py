"""Kiểm thử đơn vị cho chessvision/llm_ollama.py (không gọi mạng thật)."""

from __future__ import annotations

import io
import json
import socket
import urllib.error
import urllib.request
from unittest.mock import patch

import pytest

from chessvision.llm_ollama import (
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT,
    OllamaError,
    make_ollama_fn,
)


class _FakeResponse:
    """Giả lập phản hồi của urllib.request.urlopen hỗ trợ context manager."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def test_make_ollama_fn_uses_env_defaults_and_posts_expected_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.delenv("OLLAMA_HOST", raising=False)

    captured: dict[str, object] = {}

    def fake_urlopen(req: urllib.request.Request, timeout: int) -> _FakeResponse:
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["content_type"] = req.get_header("Content-type")
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResponse(json.dumps({"response": "Nước e4 tốt."}).encode("utf-8"))

    llm_fn = make_ollama_fn()
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        result = llm_fn("Phân tích nước 1")

    assert result == "Nước e4 tốt."
    assert captured["url"] == "http://127.0.0.1:11434/api/generate"
    assert captured["method"] == "POST"
    assert captured["content_type"] == "application/json"
    assert captured["timeout"] == DEFAULT_TIMEOUT
    assert captured["payload"] == {
        "model": "qwen2.5:3b",
        "prompt": "Phân tích nước 1",
        "stream": False,
        "options": {"temperature": DEFAULT_TEMPERATURE},
    }


@pytest.mark.parametrize(
    ("host", "expected_url"),
    [
        ("localhost:11434", "http://localhost:11434/api/generate"),
        ("http://localhost:11434", "http://localhost:11434/api/generate"),
        ("http://127.0.0.1:11434/", "http://127.0.0.1:11434/api/generate"),
        ("localhost", "http://localhost/api/generate"),
    ],
)
def test_make_ollama_fn_accepts_valid_local_hosts(
    host: str, expected_url: str
) -> None:
    seen_urls: list[str] = []

    def fake_urlopen(req: urllib.request.Request, timeout: int) -> _FakeResponse:
        seen_urls.append(req.full_url)
        return _FakeResponse(b'{"response": "ok"}')

    llm_fn = make_ollama_fn(model="llama3.2", host=host)
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        assert llm_fn("hi") == "ok"

    assert seen_urls == [expected_url]


@pytest.mark.parametrize(
    "bad_host",
    [
        "",
        "   ",
        "example.com:11434",
        "http://192.168.1.10:11434",
        "0.0.0.0:11434",
        "http://localhost.evil.com:11434",
        "127.0.0.2:11434",
        "ftp://localhost:11434",
        "http://user:pass@localhost:11434",
        "http://localhost:11434/extra",
        "http://localhost:notaport",
    ],
)
def test_make_ollama_fn_rejects_invalid_hosts(bad_host: str) -> None:
    with pytest.raises(OllamaError, match="Invalid Ollama host"):
        make_ollama_fn(model="llama3.2", host=bad_host)


def test_make_ollama_fn_requires_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    with pytest.raises(OllamaError, match="OLLAMA_MODEL"):
        make_ollama_fn()


def test_ollama_connection_error_raises_ollama_error() -> None:
    llm_fn = make_ollama_fn(model="llama3.2", host="127.0.0.1:11434")
    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError("Connection refused"),
    ):
        with pytest.raises(OllamaError, match="Cannot connect to Ollama"):
            llm_fn("hello")


def test_ollama_http_error_raises_ollama_error() -> None:
    llm_fn = make_ollama_fn(model="llama3.2", host="127.0.0.1:11434")
    http_err = urllib.error.HTTPError(
        url="http://127.0.0.1:11434/api/generate",
        code=404,
        msg="Not Found",
        hdrs=None,
        fp=io.BytesIO(b'{"error":"model not found"}'),
    )
    with patch("urllib.request.urlopen", side_effect=http_err):
        with pytest.raises(OllamaError, match="HTTP error 404"):
            llm_fn("hello")


@pytest.mark.parametrize(
    "exc",
    [
        socket.timeout("timed out"),
        urllib.error.URLError(socket.timeout("timed out")),
    ],
)
def test_ollama_timeout_raises_ollama_error(exc: Exception) -> None:
    llm_fn = make_ollama_fn(model="llama3.2", host="127.0.0.1:11434")
    with patch("urllib.request.urlopen", side_effect=exc):
        with pytest.raises(OllamaError, match="timed out"):
            llm_fn("hello")


def test_ollama_invalid_response_raises_ollama_error() -> None:
    llm_fn = make_ollama_fn(model="llama3.2", host="127.0.0.1:11434")
    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResponse(b"not-json"),
    ):
        with pytest.raises(OllamaError, match="Invalid JSON"):
            llm_fn("hello")

    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResponse(b'{"done": true}'),
    ):
        with pytest.raises(OllamaError, match="missing 'response'"):
            llm_fn("hello")


def test_detect_ollama_model_prefers_llama32() -> None:
    from chessvision.llm_ollama import detect_ollama_model

    tags_body = json.dumps(
        {"models": [{"name": "qwen3.5:4b"}, {"name": "llama3.2:3b"}]}
    ).encode("utf-8")
    with patch("urllib.request.urlopen", return_value=_FakeResponse(tags_body)):
        assert detect_ollama_model(host="127.0.0.1:11434") == "llama3.2:3b"

    only_other = json.dumps({"models": [{"name": "qwen3.5:4b"}]}).encode("utf-8")
    with patch("urllib.request.urlopen", return_value=_FakeResponse(only_other)):
        assert detect_ollama_model(host="127.0.0.1:11434") == ""

    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
        assert detect_ollama_model(host="127.0.0.1:11434") == ""
