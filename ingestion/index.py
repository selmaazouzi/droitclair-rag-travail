"""Rebuild the index from scratch: embed every article, then recreate the ``articles``
table and fill it in one transaction (ARCHITECTURE §8, §9.4).

There are no migrations: the schema is ``app.db``, created here. The API keeps
answering from the previous index until the transaction commits.
"""

import asyncio
import logging
from collections.abc import Sequence

from sqlalchemy import Connection, text
from sqlalchemy.ext.asyncio import AsyncSession

from app import db
from app.embeddings import Embedder
from ingestion.code_travail import Article

logger = logging.getLogger(__name__)


def recreate_tables(connection: Connection) -> None:
    """Drop and recreate every table of ``app.db`` (and the pgvector extension)."""
    connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    db.Base.metadata.drop_all(connection)
    db.Base.metadata.create_all(connection)


async def rebuild_index(
    session: AsyncSession, articles: Sequence[Article], embedder: Embedder
) -> None:
    """Replace the whole index with ``articles``. Does not commit."""
    if embedder.dimension != db.EMBEDDING_DIM:
        raise ValueError(
            f"{embedder.model_name} produces {embedder.dimension}-dimensional vectors, "
            f"the database expects {db.EMBEDDING_DIM}."
        )
    texts = [article.text for article in articles]
    logger.info("Embedding %d articles with %s", len(texts), embedder.model_name)
    vectors = await asyncio.to_thread(embedder.embed_documents, texts)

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
