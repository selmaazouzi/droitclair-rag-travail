"""Rebuild the index: embed every article, recreate and fill ``articles``, log the run.

All in one transaction: the API keeps answering from the previous index until it commits,
and a failed run leaves no row in ``index_runs``.
"""

import asyncio
import logging
import time
from collections.abc import Sequence
from datetime import UTC, date, datetime

from sqlalchemy import Connection, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app import db
from app.embeddings import Embedder
from ingestion.code_travail import Article

logger = logging.getLogger(__name__)


def recreate_tables(connection: Connection) -> None:
    """Drop and recreate ``articles``; create ``index_runs`` only if missing (it is kept)."""
    connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    db.Base.metadata.drop_all(connection, tables=[db.Base.metadata.tables["articles"]])
    db.Base.metadata.create_all(connection)


async def rebuild_index(
    session: AsyncSession,
    articles: Sequence[Article],
    embedder: Embedder,
    *,
    code_version: date | None = None,
) -> db.IndexRun:
    """Replace the whole index with ``articles`` and record the run. Does not commit."""
    if embedder.dimension != db.EMBEDDING_DIM:
        raise ValueError(
            f"{embedder.model_name} produces {embedder.dimension}-dimensional vectors, "
            f"the database expects {db.EMBEDDING_DIM}."
        )
    started_at, started = datetime.now(UTC), time.perf_counter()
    texts = [article.text for article in articles]
    logger.info("Embedding %d articles with %s", len(texts), embedder.model_name)
    vectors = await asyncio.to_thread(embedder.embed_documents, texts)
    embedding_s = time.perf_counter() - started

    connection = await session.connection()
    await connection.run_sync(recreate_tables)
    session.add_all(
        db.Article(
            source_id=article.source_id,
            article_num=article.article_num,
            title=article.title,
            url=article.url,
            valid_from=article.valid_from,
            content=content,
            embedding=vector,
            embedding_model=embedder.model_name,
        )
        for article, content, vector in zip(articles, texts, vectors, strict=True)
    )
    await session.flush()

    # Sizes as PostgreSQL stores them (a vector takes about 4 bytes per number).
    vector_bytes, table_bytes = (
        await session.execute(
            select(
                func.coalesce(func.avg(func.pg_column_size(db.Article.embedding)), 0),
                func.pg_total_relation_size("articles"),
            )
        )
    ).one()
    run = db.IndexRun(
        started_at=started_at,
        code_version=code_version,
        article_count=len(articles),
        total_chars=sum(len(t) for t in texts),
        embedding_model=embedder.model_name,
        embedding_dim=embedder.dimension,
        device=embedder.device,
        vector_bytes=round(vector_bytes),
        article_bytes=table_bytes // len(articles) if articles else 0,
        table_bytes=table_bytes,
        embedding_s=round(embedding_s, 1),
        duration_s=round(time.perf_counter() - started, 1),
    )
    session.add(run)
    await session.flush()
    return run
