"""POST /chat — answer a question as Server-Sent Events (ARCHITECTURE §11).

Events, in order: ``passages``, ``token`` (repeated), ``sources``, ``notice``, ``done``;
or ``error`` at any point. Each event is ``event: <name>`` then ``data: <json>``.
Nothing is stored: each question is answered on its own.

Thin layer over ``app.pipeline``: no retrieval or prompting logic here.
"""

import functools
import json
import logging
import threading
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import get_settings
from app.db.session import get_sessionmaker
from app.embeddings import Embedder, SentenceTransformerEmbedder
from app.llm import LLMClient, LLMError, create_llm_client
from app.pipeline import AnswerResult, Done, RetrievalDone, Token, answer_question
from app.prompts import Prompt, load_prompt
from app.retrieval.dense import RetrievedChunk

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

MAX_QUESTION_CHARS = 2000


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


@dataclass(frozen=True, slots=True)
class ChatServices:
    embedder: Embedder
    prompt: Prompt
    llm_factory: Callable[[], LLMClient]  # one client per request
    top_k: int
    temperature: float


_services_lock = threading.Lock()


@functools.cache
def _build_services() -> ChatServices:
    settings = get_settings()
    return ChatServices(
        embedder=SentenceTransformerEmbedder(
            settings.embedding_model, device=settings.embedding_device
        ),
        prompt=load_prompt(settings.prompt_system_version),
        llm_factory=functools.partial(create_llm_client, settings),
        top_k=settings.rerank_top_n,
        temperature=settings.llm_temperature,
    )


def get_chat_services() -> ChatServices:
    """Loaded on the first question (the embedding model takes a few seconds), then reused."""
    with _services_lock:
        return _build_services()


def get_chat_sessionmaker() -> async_sessionmaker[AsyncSession]:
    return get_sessionmaker()


def _sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _passage_payload(ref: int, passage: RetrievedChunk) -> dict[str, Any]:
    body = passage.content.split("\n", 2)[-1]  # without the 2-line header
    return {
        "ref": ref,
        "title": passage.title,
        "article_num": passage.article_num,
        "url": passage.url,
        "score": round(passage.score, 4),
        "excerpt": body[:300],
    }


def _sources_payload(result: AnswerResult) -> list[dict[str, Any]]:
    return [
        {
            "ref": s.ref,
            "title": s.title,
            "article_num": s.article_num,
            "url": s.url,
            "updated": s.updated.isoformat() if s.updated else None,
        }
        for s in result.sources
    ]


def _done_payload(result: AnswerResult) -> dict[str, Any]:
    usage = result.usage
    return {
        "latency_ms": result.latency_ms,
        "usage": None
        if usage is None
        else {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "cost_usd": usage.cost_usd,
        },
        "model": result.model,
        "prompt_version": result.prompt_version,
        "answer": result.answer,  # final text: invalid citations removed
        "invalid_citations": list(result.citations.invalid),
        "uncited_answer": result.citations.uncited_answer,
    }


async def _events(
    question: str, services: ChatServices, sessionmaker: async_sessionmaker[AsyncSession]
) -> AsyncIterator[str]:
    try:
        llm = services.llm_factory()
    except LLMError as exc:
        yield _sse("error", {"code": "llm_unavailable", "message": str(exc)})
        return

    try:
        result: AnswerResult | None = None
        async with sessionmaker() as session:
            async for event in answer_question(
                question,
                session=session,
                embedder=services.embedder,
                llm=llm,
                prompt=services.prompt,
                top_k=services.top_k,
                temperature=services.temperature,
            ):
                if isinstance(event, RetrievalDone):
                    passages = [_passage_payload(i, p) for i, p in enumerate(event.passages, 1)]
                    yield _sse("passages", passages)
                elif isinstance(event, Token):
                    yield _sse("token", {"text": event.text})
                elif isinstance(event, Done):
                    result = event.result
        if result is None:  # pragma: no cover - the pipeline always ends with Done
            raise RuntimeError("pipeline ended without a result")

        yield _sse("sources", _sources_payload(result))
        yield _sse("notice", {"text": result.notice})
        yield _sse("done", _done_payload(result))
    except LLMError as exc:
        yield _sse("error", {"code": "llm_error", "message": str(exc)})
    except Exception:
        logger.exception("Unexpected error while answering")
        yield _sse("error", {"code": "internal_error", "message": "Erreur interne du serveur."})
    finally:
        await llm.aclose()


@router.post(
    "/chat",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def chat(
    body: ChatRequest,
    services: Annotated[ChatServices, Depends(get_chat_services)],
    sessionmaker: Annotated[async_sessionmaker[AsyncSession], Depends(get_chat_sessionmaker)],
) -> StreamingResponse:
    return StreamingResponse(
        _events(body.message, services, sessionmaker),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
