"""Index rebuild against a real PostgreSQL + pgvector, with a fake embedding model."""

import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.db import Article as ArticleRow
from app.db import IndexRun
from ingestion.code_travail import Article
from ingestion.index import append_to_history, rebuild_index
from tests.fakes import FakeEmbedder
from tests.integration.helpers import article

DOCS = [
    article("L1221-19", "La période d'essai des cadres dure au maximum quatre mois."),
    article("L1243-13", "Le contrat à durée déterminée peut être renouvelé deux fois."),
    article("L1237-19", "La rupture conventionnelle collective exclut tout licenciement."),
]


@pytest.fixture
async def session(engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session


async def rebuild(
    session: AsyncSession, docs: Sequence[Article], embedder: FakeEmbedder | None = None
) -> IndexRun:
    run = await rebuild_index(session, docs, embedder or FakeEmbedder())
    await session.commit()
    return run


async def stored(session: AsyncSession) -> list[ArticleRow]:
    return list(await session.scalars(select(ArticleRow).order_by(ArticleRow.article_num)))


async def test_rebuild_stores_every_article_with_its_vector(session: AsyncSession) -> None:
    await rebuild(session, DOCS)

    rows = await stored(session)
    assert [r.article_num for r in rows] == ["L1221-19", "L1237-19", "L1243-13"]
    assert rows[0].content.startswith("[Code du travail — Article L1221-19]")
    assert {r.embedding_model for r in rows} == {"fake-bow"}
    assert all(len(r.embedding) == 1024 for r in rows)


async def test_rebuild_replaces_the_previous_index(session: AsyncSession) -> None:
    await rebuild(session, DOCS)
    await rebuild(session, [article("L1221-19", "Nouvelle rédaction."), DOCS[1]])

    rows = await stored(session)
    assert [r.article_num for r in rows] == ["L1221-19", "L1243-13"]
    assert "Nouvelle rédaction." in rows[0].content


async def test_each_rebuild_is_recorded_and_the_history_is_kept(session: AsyncSession) -> None:
    runs_before = await session.scalar(select(func.count()).select_from(IndexRun))

    first = await rebuild(session, DOCS)
    second = await rebuild(session, DOCS[:2])

    assert await session.scalar(select(func.count()).select_from(IndexRun)) == runs_before + 2
    assert second.id > first.id
    assert (second.article_count, second.embedding_model, second.device) == (2, "fake-bow", "cpu")
    assert second.total_chars == sum(len(d.text) for d in DOCS[:2])
    assert (second.embedding_dim, second.vector_precision) == (1024, "float32")
    assert 4 * 1024 <= second.vector_bytes <= 4 * 1024 + 8  # 4 bytes per number + header
    assert 0 < second.article_bytes < second.table_bytes
    assert 0 <= second.embedding_s <= second.duration_s


async def test_runs_are_appended_to_the_json_history(session: AsyncSession, tmp_path: Path) -> None:
    first = await rebuild(session, DOCS)
    second = await rebuild(session, DOCS[:2])

    append_to_history(tmp_path, first)
    path = append_to_history(tmp_path, second)

    runs = json.loads(path.read_text())
    assert path.name == "index_runs.json"
    assert [r["id"] for r in runs] == [first.id, second.id]  # oldest first
    assert runs[1]["article_count"] == 2 and runs[1]["vector_bytes"] == second.vector_bytes
    assert runs[1]["started_at"] == second.started_at.isoformat()
    assert runs[1]["code_version"] is None


async def test_rejects_a_model_with_the_wrong_dimension(session: AsyncSession) -> None:
    with pytest.raises(ValueError, match="1024"):
        await rebuild_index(session, DOCS, FakeEmbedder(dimension=384))
