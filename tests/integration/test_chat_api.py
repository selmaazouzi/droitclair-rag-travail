"""POST /chat end to end: SSE events, on a real PostgreSQL with fake models."""

from collections.abc import AsyncIterator, Sequence

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.api.chat import ChatServices, get_chat_services, get_chat_sessionmaker
from app.llm import ChatMessage, LLMChunk, LLMClient, LLMError
from app.main import create_app
from app.prompts import load_prompt
from ingestion.index import rebuild_index
from tests.fakes import FakeEmbedder, FakeLLM
from tests.integration.helpers import article
from ui.sse_client import SSEEvent, parse_sse

DOCS = [
    article("L1243-13-1", "Le contrat de travail à durée déterminée est renouvelable deux fois."),
    article("L1221-19", "La période d'essai des cadres est de quatre mois."),
]
QUESTION = "Combien de fois un contrat à durée déterminée est-il renouvelable ?"


class BrokenLLM:
    model = "broken"

    async def stream(
        self, messages: Sequence[ChatMessage], *, temperature: float
    ) -> AsyncIterator[LLMChunk]:
        yield LLMChunk(text="Début")
        raise LLMError("Provider returned error")

    async def aclose(self) -> None:
        return None


@pytest.fixture
async def maker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    maker = async_sessionmaker(engine, expire_on_commit=False)
    async with maker() as session, session.begin():
        await rebuild_index(session, DOCS, FakeEmbedder())
    return maker


def client_for(maker: async_sessionmaker[AsyncSession], llm_factory: object) -> AsyncClient:
    app = create_app()
    app.dependency_overrides[get_chat_sessionmaker] = lambda: maker
    app.dependency_overrides[get_chat_services] = lambda: ChatServices(
        embedder=FakeEmbedder(),
        prompt=load_prompt("system_v1"),
        llm_factory=llm_factory,  # type: ignore[arg-type]
        top_k=2,
        temperature=0.1,
    )
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def post_chat(client: AsyncClient, **body: object) -> list[SSEEvent]:
    response = await client.post("/chat", json=body)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    return list(parse_sse(response.text.split("\n")))


async def test_chat_streams_events_in_order(
    maker: async_sessionmaker[AsyncSession],
) -> None:
    def llm() -> LLMClient:
        return FakeLLM("Deux fois [1], voir aussi [9].")

    async with client_for(maker, llm) as client:
        events = await post_chat(client, message=QUESTION)

    names = [e.event for e in events]
    assert names[0] == "passages"
    assert set(names[1:-3]) == {"token"}
    assert names[-3:] == ["sources", "notice", "done"]

    passages = events[0]
    assert passages.data[0]["article_num"] == "L1243-13-1"
    assert "renouvelable deux fois" in passages.data[0]["excerpt"]
    assert "".join(e.data["text"] for e in events if e.event == "token") == (
        "Deux fois [1], voir aussi [9]."
    )
    sources, notice, done = events[-3:]
    assert sources.data == [
        {
            "ref": 1,
            "title": "Article L1243-13-1",
            "article_num": "L1243-13-1",
            "url": "https://www.legifrance.gouv.fr/codes/article_lc/ID-L1243-13-1",
            "updated": "2017-09-24",
        }
    ]
    assert "pas un conseil personnalisé" in notice.data["text"]
    assert done.data["answer"] == "Deux fois [1], voir aussi."
    assert done.data["invalid_citations"] == [9]
    assert done.data["usage"]["prompt_tokens"] == 100


async def test_llm_failure_mid_stream_sends_an_error_event(
    maker: async_sessionmaker[AsyncSession],
) -> None:
    async with client_for(maker, BrokenLLM) as client:
        events = await post_chat(client, message=QUESTION)

    assert events[-1].event == "error"
    assert events[-1].data["code"] == "llm_error"
