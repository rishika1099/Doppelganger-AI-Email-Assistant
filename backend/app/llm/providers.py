"""LLM providers behind one tiny async interface.

Every provider talks plain HTTP through httpx, so no vendor SDKs are required:
  - ollama     local models (default, fully private)
  - gemini     Google Gemini API (API key)
  - vertex     Gemini on Vertex AI, billed to a Google Cloud project (uses gcloud credentials)
  - anthropic  Claude via the Messages API
  - openai     any OpenAI-compatible server (OpenAI, LM Studio, vLLM, Groq, ...)
  - fake       deterministic offline provider used by tests and the eval smoke run
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from collections import deque

import httpx

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class RateLimiter:
    """Sliding-window limiter (requests per minute). 0 disables it."""

    def __init__(self, rpm: int):
        self.rpm = rpm
        self._times: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        if self.rpm <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            while self._times and now - self._times[0] > 60:
                self._times.popleft()
            if len(self._times) >= self.rpm:
                wait = 60 - (now - self._times[0]) + 0.05
                logger.info("Rate limit reached, waiting %.1fs", wait)
                await asyncio.sleep(wait)
            self._times.append(time.monotonic())


class LLMProvider(ABC):
    name = "base"
    default_model = ""

    def __init__(self, model: str = "", base_url: str = "", api_key: str = "", timeout: float = 90.0,
                 rate_limit_rpm: int = 0):
        self.model = model or self.default_model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.limiter = RateLimiter(rate_limit_rpm)

    async def complete(self, system: str, user: str, *, json_mode: bool = False, temperature: float = 0.4,
                       max_tokens: int = 700) -> str:
        await self.limiter.acquire()
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                return (await self._complete(system, user, json_mode, temperature, max_tokens)).strip()
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                status = exc.response.status_code
                if status not in (429, 500, 502, 503, 504, 529):
                    raise LLMError(f"{self.name} returned HTTP {status}: request rejected") from exc
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
            await asyncio.sleep(1.5 * (2**attempt))
        raise LLMError(f"{self.name} request failed after retries: {type(last_exc).__name__}")

    @abstractmethod
    async def _complete(self, system: str, user: str, json_mode: bool, temperature: float,
                        max_tokens: int) -> str: ...

    async def health(self) -> bool:
        try:
            out = await asyncio.wait_for(self.complete("Reply with OK.", "ping", max_tokens=5), timeout=20)
            return bool(out)
        except Exception as exc:  # noqa: BLE001 - health must never raise
            logger.warning("LLM health check failed: %s", type(exc).__name__)
            return False

    async def _post(self, url: str, payload: dict, headers: dict | None = None) -> dict:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, json=payload, headers=headers or {})
            resp.raise_for_status()
            return resp.json()


class OllamaProvider(LLMProvider):
    name = "ollama"
    default_model = "llama3.1"

    async def _complete(self, system, user, json_mode, temperature, max_tokens):
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if json_mode:
            payload["format"] = "json"
        data = await self._post(f"{self.base_url or 'http://localhost:11434'}/api/chat", payload)
        return data["message"]["content"]

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{self.base_url or 'http://localhost:11434'}/api/tags")
                resp.raise_for_status()
                names = {m.get("name", "") for m in resp.json().get("models", [])}
                return any(n == self.model or n.split(":")[0] == self.model.split(":")[0] for n in names)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ollama health check failed: %s", type(exc).__name__)
            return False


def _gemini_payload(system: str, user: str, json_mode: bool, temperature: float, max_tokens: int) -> dict:
    config: dict = {"temperature": temperature, "maxOutputTokens": max_tokens}
    if json_mode:
        config["responseMimeType"] = "application/json"
    return {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": config,
    }


def _gemini_text(data: dict) -> str:
    try:
        return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    except (KeyError, IndexError) as exc:
        raise LLMError("Unexpected Gemini response format") from exc


class GeminiProvider(LLMProvider):
    name = "gemini"
    default_model = "gemini-2.5-flash"

    async def _complete(self, system, user, json_mode, temperature, max_tokens):
        if not self.api_key:
            raise LLMError("Set LLM_API_KEY (or GEMINI_API_KEY) to use Gemini")
        base = self.base_url or "https://generativelanguage.googleapis.com/v1beta"
        payload = _gemini_payload(system, user, json_mode, temperature, max_tokens)
        data = await self._post(f"{base}/models/{self.model}:generateContent", payload,
                                {"x-goog-api-key": self.api_key})
        return _gemini_text(data)


def _gcloud(*args: str) -> str:
    exe = shutil.which("gcloud")
    if not exe:
        return ""
    try:
        out = subprocess.run([exe, *args], capture_output=True, text=True, timeout=30, check=True)
    except (subprocess.SubprocessError, OSError):
        return ""
    return out.stdout.strip()


class VertexProvider(LLMProvider):
    """Gemini through Vertex AI, so usage is billed to a Google Cloud project (and its credits).

    Project: VERTEX_PROJECT or GOOGLE_CLOUD_PROJECT, else the gcloud default project.
    Region: VERTEX_LOCATION (default "global").
    Auth: LLM_API_KEY if it holds an OAuth access token, else `gcloud auth application-default
    print-access-token` (run `gcloud auth application-default login` once). Tokens are cached ~45 min.
    """

    name = "vertex"
    default_model = "gemini-2.5-flash"
    _TOKEN_TTL = 45 * 60

    def __init__(self, *args, project: str = "", location: str = "", **kwargs):
        super().__init__(*args, **kwargs)
        self.project = project or os.environ.get("VERTEX_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        self.location = location or os.environ.get("VERTEX_LOCATION", "global")
        self._token = ""
        self._token_at = 0.0

    async def _access_token(self) -> str:
        if self.api_key:
            return self.api_key
        if self._token and time.monotonic() - self._token_at < self._TOKEN_TTL:
            return self._token
        token = await asyncio.to_thread(_gcloud, "auth", "application-default", "print-access-token")
        if not token:
            token = await asyncio.to_thread(_gcloud, "auth", "print-access-token")
        if not token:
            raise LLMError("No Google Cloud credentials. Run: gcloud auth application-default login")
        self._token, self._token_at = token, time.monotonic()
        return token

    def endpoint(self) -> str:
        host = "aiplatform.googleapis.com" if self.location == "global" else f"{self.location}-aiplatform.googleapis.com"
        base = self.base_url or f"https://{host}/v1"
        return (f"{base}/projects/{self.project}/locations/{self.location}"
                f"/publishers/google/models/{self.model}:generateContent")

    async def _complete(self, system, user, json_mode, temperature, max_tokens):
        if not self.project:
            self.project = await asyncio.to_thread(_gcloud, "config", "get-value", "project")
        if not self.project:
            raise LLMError("Set VERTEX_PROJECT (or GOOGLE_CLOUD_PROJECT) to your Google Cloud project ID")
        payload = _gemini_payload(system, user, json_mode, temperature, max_tokens)
        for attempt in range(2):
            token = await self._access_token()
            headers = {"Authorization": f"Bearer {token}", "x-goog-user-project": self.project}
            try:
                return _gemini_text(await self._post(self.endpoint(), payload, headers))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 401 or self.api_key or attempt:
                    raise
                self._token = ""  # token expired: fetch a fresh one and try once more
        raise LLMError("unreachable")


class AnthropicProvider(LLMProvider):
    name = "anthropic"
    default_model = "claude-haiku-5-5"

    async def _complete(self, system, user, json_mode, temperature, max_tokens):
        if not self.api_key:
            raise LLMError("Set LLM_API_KEY (or ANTHROPIC_API_KEY) to use Claude")
        if json_mode:
            system += "\nRespond with a single JSON object and nothing else."
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        data = await self._post(f"{self.base_url or 'https://api.anthropic.com'}/v1/messages", payload, headers)
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")


class OpenAICompatProvider(LLMProvider):
    name = "openai"
    default_model = "gpt-4o-mini"

    async def _complete(self, system, user, json_mode, temperature, max_tokens):
        payload: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = await self._post(f"{self.base_url or 'https://api.openai.com/v1'}/chat/completions", payload, headers)
        return data["choices"][0]["message"]["content"] or ""


class FakeProvider(LLMProvider):
    """Offline provider. Classifies with keyword rules and writes a reply from the best retrieved example.

    It exists so the whole pipeline (API, extension, eval) can run with no model installed.
    """

    name = "fake"
    default_model = "fake-1"

    async def _complete(self, system, user, json_mode, temperature, max_tokens):
        from app.taxonomy import keyword_artifacts, keyword_intents

        if json_mode:
            email = _between(user, "<email>", "</email>") or user
            return json.dumps({
                "intents": list(keyword_intents(email)) or ["general_inquiry"],
                "artifacts": list(keyword_artifacts(email)),
                "topic": "",
            })
        example = _between(user, "<reply>", "</reply>")
        greeting = "Hi,"
        sender = _between(user, "<sender_name>", "</sender_name>")
        if sender:
            greeting = f"Hi {sender},"
        if example and "\n" in example:
            body = example.split("\n", 1)[1].strip()
        else:
            body = example or "Thanks for your email."
        return f"{greeting}\n\n{body}"

    async def health(self) -> bool:
        return True


def _between(text: str, start: str, end: str) -> str:
    m = re.search(re.escape(start) + r"(.*?)" + re.escape(end), text, re.S)
    return m.group(1).strip() if m else ""


PROVIDERS: dict[str, type[LLMProvider]] = {
    "ollama": OllamaProvider,
    "gemini": GeminiProvider,
    "vertex": VertexProvider,
    "anthropic": AnthropicProvider,
    "claude": AnthropicProvider,
    "openai": OpenAICompatProvider,
    "fake": FakeProvider,
}


def build_provider(name: str, **kwargs) -> LLMProvider:
    try:
        cls = PROVIDERS[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown LLM_PROVIDER '{name}'. Choose one of: {', '.join(sorted(PROVIDERS))}") from exc
    return cls(**kwargs)


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM response (handles ``` fences and chatter)."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    depth, start = 0, -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    obj = json.loads(text[start : i + 1])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    start = -1
    raise ValueError("No JSON object found in LLM output")
