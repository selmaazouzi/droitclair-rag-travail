"""OpenAI-compatible LLM client against fake HTTP servers: streams, usage, errors. No network."""

import json

import httpx
import pytest

from app.config import Settings
from app.llm import ChatMessage, LLMChunk, LLMError, create_llm_client
from app.llm.openai_compat import OpenAICompatibleClient

MESSAGES = [ChatMessage("system", "S"), ChatMessage("user", "Q")]


async def collect(client: OpenAICompatibleClient) -> list[LLMChunk]:
    try:
        return [chunk async for chunk in client.stream(MESSAGES, temperature=0.1)]
    finally:
        await client.aclose()


# --- OpenRouter (default): server-sent events, usage and cost ----------------------


def sse(*events: object) -> bytes:
    lines = [": OPENROUTER PROCESSING\n\n"]  # keep-alive comment, must be ignored
    lines += [f"data: {json.dumps(e)}\n\n" for e in events]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


async def test_openrouter_streams_sse_with_usage_and_cost() -> None:
    body = sse(
        {"choices": [{"delta": {"role": "assistant", "content": "Deux "}}]},
        {"choices": [{"delta": {"content": [{"type": "text", "text": "fois"}]}}]},
        {"choices": [{"delta": {"content": " [1]."}}]},
        {
            "choices": [{"delta": {"content": ""}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1700, "completion_tokens": 300, "cost": 0.00026},
        },
    )
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=body)

    client = OpenAICompatibleClient(
        api_key="sk-or-test",
        model="mistralai/mistral-small-3.2-24b-instruct",
        base_url="https://openrouter.ai/api/v1",
        transport=httpx.MockTransport(handler),
    )
    chunks = await collect(client)

    assert "".join(c.text for c in chunks) == "Deux fois [1]."
    usage = chunks[-1].usage
    assert usage is not None and (usage.prompt_tokens, usage.completion_tokens) == (1700, 300)
    assert usage.cost_usd == 0.00026
    request = seen[0]
    assert request.url.path == "/api/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer sk-or-test"
    assert request.headers["X-Title"] == "DroitClair"
    sent = json.loads(request.content)
    assert sent["model"] == "mistralai/mistral-small-3.2-24b-instruct"
    assert sent["stream"] is True and sent["usage"] == {"include": True}
    assert "stream_options" not in sent


async def test_openrouter_error_after_stream_started() -> None:
    body = sse({"error": {"code": 502, "message": "Provider returned error"}})
    transport = httpx.MockTransport(lambda r: httpx.Response(200, content=body))
    client = OpenAICompatibleClient(api_key="k", model="m", transport=transport)
    with pytest.raises(LLMError, match="Provider returned error"):
        await collect(client)


async def test_openrouter_http_error() -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(401, text="No auth credentials found"))
    client = OpenAICompatibleClient(api_key="bad", model="m", transport=transport)
    with pytest.raises(LLMError, match=r"openrouter\.ai HTTP 401"):
        await collect(client)


# --- Other OpenAI-compatible providers ------------------------------------------------


async def test_other_provider_uses_standard_usage_option_and_reports_no_cost() -> None:
    # OpenAI-style stream: the usage event comes last, with no choices and no cost.
    body = sse(
        {"choices": [{"delta": {"content": "Oui [1]."}}]},
        {"choices": [], "usage": {"prompt_tokens": 1200, "completion_tokens": 40}},
    )
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=body)

    client = OpenAICompatibleClient(
        api_key="sk-test",
        model="gpt-test",
        base_url="https://api.openai.com/v1",
        transport=httpx.MockTransport(handler),
    )
    chunks = await collect(client)

    assert "".join(c.text for c in chunks) == "Oui [1]."
    usage = chunks[-1].usage
    assert usage is not None and (usage.prompt_tokens, usage.completion_tokens) == (1200, 40)
    assert usage.cost_usd is None
    request = seen[0]
    assert request.url == "https://api.openai.com/v1/chat/completions"
    assert "X-Title" not in request.headers
    sent = json.loads(request.content)
    assert sent["stream_options"] == {"include_usage": True} and "usage" not in sent


async def test_errors_name_the_provider() -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(429, text="Rate limit"))
    client = OpenAICompatibleClient(
        api_key="k", model="m", base_url="https://api.mistral.ai/v1", transport=transport
    )
    with pytest.raises(LLMError, match=r"api\.mistral\.ai HTTP 429"):
        await collect(client)


# --- Factory ------------------------------------------------------------------------


def test_factory_defaults_to_openrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-or-test")
    client = create_llm_client(Settings(_env_file=None))  # type: ignore[call-arg]
    assert isinstance(client, OpenAICompatibleClient)
    assert client.model == "mistralai/mistral-small-3.2-24b-instruct"


def test_factory_uses_the_configured_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "gpt-test")
    client = create_llm_client(Settings(_env_file=None))  # type: ignore[call-arg]
    assert client.model == "gpt-test"


def test_factory_requires_an_api_key() -> None:
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        create_llm_client(Settings(_env_file=None))  # type: ignore[call-arg]
