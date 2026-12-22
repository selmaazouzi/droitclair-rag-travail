"""Rebuild the index: embed every article, recreate and fill ``articles``, log the run.

All in one transaction: the API keeps answering from the previous index until it commits,
and a failed run leaves no row in ``index_runs``. Once committed, the run is also appended
to ``index_runs.json``, next to ``toc.json``.
"""

import asyncio
import json
import logging
import time
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pgvector.sqlalchemy import BIT, HALFVEC, SPARSEVEC, VECTOR
from sqlalchemy import Connection, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.types import TypeEngine

from app import db
from app.embeddings import Embedder
from ingestion.code_travail import Article, write_json

RUNS_FILE = "index_runs.json"

logger = logging.getLogger(__name__)


def vector_precision(column_type: TypeEngine[object]) -> str:
    """How pgvector stores each number of a vector column of this type."""
    if isinstance(column_type, HALFVEC):
        return "float16"
    if isinstance(column_type, BIT):
        return "1 bit"
    if isinstance(column_type, SPARSEVEC):
        return "float32 (sparse)"
    if isinstance(column_type, VECTOR):
        return "float32"
    raise ValueError(f"Not a pgvector type: {column_type!r}")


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
        vector_precision=vector_precision(db.Article.__table__.c.embedding.type),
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


def run_record(run: db.IndexRun) -> dict[str, Any]:
    """The run as JSON: same fields as the ``index_runs`` table."""
    return {
        column.key: value.isoformat() if isinstance(value, date) else value
        for column in db.IndexRun.__table__.columns
        if (value := getattr(run, column.key)) is not None or column.nullable
    }


def append_to_history(snapshot: Path, run: db.IndexRun) -> Path:
    """Add the run to ``index_runs.json`` (a list, oldest first) in the snapshot folder."""
    path = snapshot / RUNS_FILE
    runs = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    write_json(path, [*runs, run_record(run)])
    return path
