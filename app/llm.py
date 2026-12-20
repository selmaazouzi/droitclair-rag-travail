"""LLM client (ARCHITECTURE §3.4): any OpenAI-compatible chat API behind ``LLMClient``.

OpenRouter (default), OpenAI, Mistral, Groq, Hugging Face...: ``POST {base_url}/chat/completions``,
streamed as server-sent events. The final event carries the token usage, requested with
the standard ``stream_options.include_usage``. OpenRouter is asked with its own
``usage.include`` instead, which also reports the cost of the call; other providers
report no cost (``cost_usd`` stays None).
"""

import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import httpx

from app.config import Settings

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
APP_TITLE = "DroitClair"  # shown in the OpenRouter dashboard (optional attribution header)

Role = Literal["system", "user", "assistant"]


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None  # reported by some APIs (OpenRouter); None otherwise


@dataclass(frozen=True, slots=True)
class LLMChunk:
    """A piece of streamed answer; the last chunk carries the token usage."""

    text: str = ""
    usage: Usage | None = None


class LLMClient(Protocol):
    @property
    def model(self) -> str: ...

    def stream(
        self, messages: Sequence[ChatMessage], *, temperature: float
    ) -> AsyncIterator[LLMChunk]: ...

    async def aclose(self) -> None: ...


def create_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_api_key is None:
        raise LLMError("LLM_API_KEY is not set in .env.")
    return OpenAICompatibleClient(
        api_key=settings.llm_api_key.get_secret_value(),
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        timeout_s=settings.llm_timeout_s,
    )


def _delta_text(content: Any) -> str:
    # Content is usually a string; some models send a list of typed parts.
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def _usage(data: dict[str, Any]) -> Usage:
    cost = data.get("cost")
    return Usage(
        prompt_tokens=data.get("prompt_tokens"),
        completion_tokens=data.get("completion_tokens"),
        cost_usd=float(cost) if cost is not None else None,
    )


class OpenAICompatibleClient:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout_s: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._model = model
        self._provider = httpx.URL(base_url).host or base_url  # named in error messages
        self._is_openrouter = self._provider.endswith("openrouter.ai")
        headers = {"Authorization": f"Bearer {api_key}"}
        if self._is_openrouter:
            headers["X-Title"] = APP_TITLE
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport, headers=headers
        )

    @property
    def model(self) -> str:
        return self._model

    async def stream(
        self, messages: Sequence[ChatMessage], *, temperature: float
    ) -> AsyncIterator[LLMChunk]:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "stream": True,
        }
        # Token counts in the final event (and, for OpenRouter, the cost).
        if self._is_openrouter:
            body["usage"] = {"include": True}
        else:
            body["stream_options"] = {"include_usage": True}
        try:
            async with self._http.stream("POST", "/chat/completions", json=body) as response:
                if response.status_code != 200:
                    detail = (await response.aread()).decode(errors="replace")[:300]
                    raise LLMError(f"{self._provider} HTTP {response.status_code}: {detail}")
                # Lines starting with ":" are keep-alive comments; only "data:" lines matter.
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line.removeprefix("data:").strip()
                    if payload == "[DONE]":
                        break
                    data = json.loads(payload)
                    if "error" in data:  # errors after the stream has started
                        error = data["error"]
                        message = error.get("message") if isinstance(error, dict) else error
                        raise LLMError(f"{self._provider}: {message}")
                    choices = data.get("choices") or []
                    delta = (choices[0].get("delta") or {}) if choices else {}
                    text = _delta_text(delta.get("content"))
                    if data.get("usage"):
                        yield LLMChunk(text=text, usage=_usage(data["usage"]))
                    elif text:
                        yield LLMChunk(text=text)
        except httpx.ConnectError as exc:
            raise LLMError(f"{self._provider} is not reachable (network?)") from exc

    async def aclose(self) -> None:
        await self._http.aclose()
