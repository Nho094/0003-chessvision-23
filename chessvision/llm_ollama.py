"""Client gọi Ollama cục bộ (chỉ localhost/127.0.0.1) bằng thư viện chuẩn."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_OLLAMA_HOST = "127.0.0.1:11434"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TIMEOUT = 30
PREFERRED_OLLAMA_MODELS: tuple[str, ...] = ("llama3.2:3b",)
_ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost"})


class OllamaError(RuntimeError):
    """Lỗi khi cấu hình hoặc gọi API Ollama cục bộ."""


def _normalize_local_base_url(host: str) -> str:
    """Chuẩn hóa và kiểm tra host Ollama chỉ thuộc 127.0.0.1 hoặc localhost."""
    raw = host.strip()
    if not raw:
        raise OllamaError("Invalid Ollama host: host cannot be empty.")

    candidate = raw if "://" in raw else f"http://{raw}"
    parsed = urllib.parse.urlsplit(candidate)

    if parsed.scheme not in {"http", "https"}:
        raise OllamaError(
            f"Invalid Ollama host '{host}': scheme must be http or https."
        )
    if parsed.username or parsed.password:
        raise OllamaError(
            f"Invalid Ollama host '{host}': credentials are not allowed."
        )
    if parsed.hostname not in _ALLOWED_HOSTS:
        raise OllamaError(
            f"Invalid Ollama host '{host}': only 127.0.0.1 or localhost is allowed."
        )
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise OllamaError(
            f"Invalid Ollama host '{host}': unexpected path, query, or fragment."
        )

    try:
        port = parsed.port
    except ValueError as exc:
        raise OllamaError(f"Invalid Ollama host '{host}': invalid port.") from exc

    netloc = f"{parsed.hostname}:{port}" if port is not None else parsed.hostname
    return f"{parsed.scheme}://{netloc}"


def make_ollama_fn(
    model: str | None = None,
    host: str | None = None,
) -> Callable[[str], str]:
    """Tạo hàm llm_fn(prompt) -> str gọi POST /api/generate tới Ollama cục bộ."""
    raw_model = model if model is not None else os.environ.get("OLLAMA_MODEL", "")
    resolved_model = raw_model.strip()
    if not resolved_model:
        raise OllamaError(
            "Ollama model is required (pass model or set OLLAMA_MODEL)."
        )

    raw_host = (
        host if host is not None else os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
    )
    base_url = _normalize_local_base_url(raw_host)
    endpoint = f"{base_url}/api/generate"

    def llm_fn(prompt: str) -> str:
        """Gửi prompt tới Ollama cục bộ và trả về chuỗi phản hồi."""
        payload = {
            "model": resolved_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": DEFAULT_TEMPERATURE},
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=DEFAULT_TIMEOUT) as response:
                raw_bytes = response.read()
        except urllib.error.HTTPError as exc:
            raise OllamaError(
                f"Ollama HTTP error {exc.code} from {endpoint}: {exc.reason}"
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise OllamaError(
                f"Ollama request timed out after {DEFAULT_TIMEOUT}s ({endpoint})."
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise OllamaError(
                    f"Ollama request timed out after {DEFAULT_TIMEOUT}s ({endpoint})."
                ) from exc
            raise OllamaError(
                f"Cannot connect to Ollama at {endpoint}: {exc.reason}"
            ) from exc
        except OSError as exc:
            raise OllamaError(
                f"Ollama connection error at {endpoint}: {exc}"
            ) from exc

        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OllamaError(
                f"Invalid JSON response from Ollama at {endpoint}."
            ) from exc

        if not isinstance(data, dict) or not isinstance(data.get("response"), str):
            raise OllamaError(
                f"Unexpected Ollama response format from {endpoint}: missing 'response' string."
            )
        return data["response"]

    return llm_fn


def detect_ollama_model(
    preferred: tuple[str, ...] = PREFERRED_OLLAMA_MODELS,
    host: str | None = None,
    timeout: float = 0.5,
) -> str:
    """Tự dò model Ollama cục bộ sẵn có (chỉ ưu tiên llama3.2:3b cho nhẹ); trả '' nếu offline."""
    raw_host = host if host is not None else os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
    try:
        base_url = _normalize_local_base_url(raw_host)
        req = urllib.request.Request(f"{base_url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return ""

    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        return ""

    available: list[str] = []
    for item in models:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            name = item["name"].strip()
            if name:
                available.append(name)

    if not available:
        return ""

    avail_set = set(available)
    for cand in preferred:
        if cand in avail_set:
            return cand
    return ""
