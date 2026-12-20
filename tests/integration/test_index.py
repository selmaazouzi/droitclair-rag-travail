"""Index rebuild against a real PostgreSQL + pgvector, with a fake embedding model."""

from collections.abc import AsyncIterator, Sequence

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.db.models import Chunk, Document
from ingestion.code_travail import Article
from ingestion.index import rebuild_index
from tests.fakes import FakeEmbedder
from tests.integration.helpers import article

DOCS = [
    article("L1221-19", "La période d'essai des cadres dure au maximum quatre mois."),
    article("L1243-13", "Le contrat à durée déterminée peut être renouvelé deux fois."),
    article("L1237-19", "La rupture conventionnelle collective exclut tout licenciement."),
]


@pytest.fixture
async def session(engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE documents CASCADE"))
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session


async def rebuild(
    session: AsyncSession, docs: Sequence[Article], embedder: FakeEmbedder | None = None
) -> None:
    await rebuild_index(session, docs, embedder or FakeEmbedder())
    await session.commit()


async def article_nums(session: AsyncSession) -> list[str | None]:
    return list(await session.scalars(select(Document.article_num).order_by(Document.article_num)))


async def test_rebuild_stores_one_embedded_chunk_per_article(session: AsyncSession) -> None:
    await rebuild(session, DOCS)

    assert await article_nums(session) == ["L1221-19", "L1237-19", "L1243-13"]
    chunks = list(await session.scalars(select(Chunk).order_by(Chunk.content)))
    assert len(chunks) == 3
    assert chunks[0].content.startswith("[Code du travail — Article L1221-19]")
    assert {c.embedding_model for c in chunks} == {"fake-bow"}


async def test_rebuild_replaces_the_previous_index(session: AsyncSession) -> None:
    await rebuild(session, DOCS)
    await rebuild(session, [article("L1221-19", "Nouvelle rédaction."), DOCS[1]])

    assert await article_nums(session) == ["L1221-19", "L1243-13"]
    assert await session.scalar(select(func.count()).select_from(Chunk)) == 2
    contents = list(await session.scalars(select(Chunk.content)))
    assert any("Nouvelle rédaction." in c for c in contents)


async def test_rejects_a_model_with_the_wrong_dimension(session: AsyncSession) -> None:
    with pytest.raises(ValueError, match="1024"):
        await rebuild_index(session, DOCS, FakeEmbedder(dimension=384))
