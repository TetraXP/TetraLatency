"""Provider catalogs and small, non-streaming chat requests."""

import json
import os
import re
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

BASES = {
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "google": "https://generativelanguage.googleapis.com/v1beta",
    "mistral": "https://api.mistral.ai/v1",
    "codestral": "https://codestral.mistral.ai/v1",
    "cerebras": "https://api.cerebras.ai/v1",
    "groq": "https://api.groq.com/openai/v1",
    "cohere": "https://api.cohere.com",
}
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MODEL_ID = re.compile(r"[\w][\w./:+@-]{0,239}", re.ASCII)
SKIP = re.compile(r"(?:embed|rerank|moderation|whisper|imagegen|imagen-|audio|transcrib|tts-|veo-|guard-|speech)", re.IGNORECASE)


class ProviderError(Exception):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request(url, key, provider, timeout, payload=None):
    headers = {"Accept": "application/json", "User-Agent": "TetraLatency/1.1"}
    if provider == "google":
        headers["x-goog-api-key"] = key
    else:
        headers["Authorization"] = "Bearer " + key
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    try:
        req = Request(url, data=data, headers=headers)
        with build_opener(NoRedirect).open(req, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ProviderError("response too large")
        body = json.loads(raw)
        if not isinstance(body, dict) or "error" in body:
            raise ProviderError("invalid response")
        return body
    except HTTPError as exc:
        exc.close()
        raise ProviderError(f"HTTP {exc.code}") from None
    except TimeoutError:
        raise ProviderError("timeout") from None
    except URLError as exc:
        reason = "timeout" if isinstance(exc.reason, TimeoutError) else "network error"
        raise ProviderError(reason) from None
    except (ValueError, OSError, HTTPException):
        raise ProviderError("invalid response") from None


def api_keys():
    root = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share")
    auth = root / "opencode/auth.json"
    try:
        data = json.loads(auth.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    keys = {}
    for name in BASES:
        saved = data.get(name) if isinstance(data, dict) else None
        value = os.getenv(name.upper() + "_API_KEY")
        if name == "google":
            value = value or os.getenv("GEMINI_API_KEY")
        if not value and isinstance(saved, dict):
            value = saved.get("key")
        if isinstance(value, str) and value.strip():
            keys[name] = value.strip()
    return keys


def valid_id(name):
    return isinstance(name, str) and MODEL_ID.fullmatch(name) is not None and ".." not in name and "//" not in name


def catalog(provider, key, timeout, send=request):
    path = {"google": "/models?pageSize=1000", "cohere": "/v1/models?endpoint=chat"}.get(provider, "/models")
    data = send(BASES[provider] + path, key, provider, timeout)
    rows = data.get("data", data.get("models"))
    if not isinstance(rows, list):
        raise ProviderError("invalid catalog")
    models = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("id") or row.get("name")
        if provider == "google":
            methods = row.get("supportedGenerationMethods")
            if not isinstance(methods, list) or "generateContent" not in methods:
                continue
            if isinstance(name, str):
                name = name.removeprefix("models/")
        if not valid_id(name) or SKIP.search(name) or row.get("active") is False:
            continue
        if provider == "openrouter":
            prices = row.get("pricing")
            if not isinstance(prices, dict) or not all(str(prices.get(k)) in ("0", "0.0") for k in ("prompt", "completion")):
                continue
        caps = row.get("capabilities")
        if provider in ("mistral", "codestral") and isinstance(caps, dict) and caps.get("completion_chat") is False:
            continue
        context = row.get("context_length") or row.get("context_window") or row.get("inputTokenLimit") or row.get("max_context_length")
        models[name] = context if type(context) is int and context > 0 else 0
    return sorted(models.items())


def has_text(provider, item):
    if not isinstance(item, dict) or item.get("error") is not None or item.get("finish_reason") == "error":
        return False
    if provider == "google":
        message = item.get("content")
        content = message.get("parts") if isinstance(message, dict) else None
    else:
        message = item if provider == "cohere" else item.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            return bool(content)
    return isinstance(content, list) and any(
        isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"] for part in content
    )


def probe(provider, model, key, timeout, send=request):
    url = BASES[provider]
    if provider == "google":
        url += "/models/" + quote(model, safe="") + ":generateContent"
        payload = {"contents": [{"parts": [{"text": "Hi"}]}], "generationConfig": {"maxOutputTokens": 1}}
        field = "candidates"
    else:
        url += "/v2/chat" if provider == "cohere" else "/chat/completions"
        payload = {"model": model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1}
        field = "message" if provider == "cohere" else "choices"
    start = time.perf_counter()
    body = send(url, key, provider, timeout, payload)
    elapsed = (time.perf_counter() - start) * 1000
    results = body.get(field)
    if provider == "cohere":
        results = [results]
    if not isinstance(results, list) or not any(has_text(provider, item) for item in results):
        raise ProviderError("no completion")
    return round(elapsed, 2)
