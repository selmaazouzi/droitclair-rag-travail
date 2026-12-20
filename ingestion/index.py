"""Rebuild the index from scratch: embed every article, then recreate the tables and fill
them in one transaction (ARCHITECTURE §8, §9.4).

There are no migrations: the schema is ``app.db.models``, created here. The API keeps
answering from the previous index until the transaction commits.
"""

import asyncio
import logging
from collections.abc import Sequence

from sqlalchemy import Connection, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import EMBEDDING_DIM, Base, Chunk, Document
from app.embeddings import Embedder
from ingestion.code_travail import Article

logger = logging.getLogger(__name__)


def recreate_tables(connection: Connection) -> None:
    """Drop and recreate every table of ``app.db.models`` (and the pgvector extension)."""
    connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(connection)
    Base.metadata.create_all(connection)


async def rebuild_index(
    session: AsyncSession, articles: Sequence[Article], embedder: Embedder
) -> None:
    """Replace the whole index with ``articles``. Does not commit."""
    if embedder.dimension != EMBEDDING_DIM:
        raise ValueError(
            f"{embedder.model_name} produces {embedder.dimension}-dimensional vectors, "
            f"the database expects {EMBEDDING_DIM}."
        )
    texts = [article.text for article in articles]
    logger.info("Embedding %d articles with %s", len(texts), embedder.model_name)
    vectors = await asyncio.to_thread(embedder.embed_documents, texts)

    connection = await session.connection()
    await connection.run_sync(recreate_tables)
    session.add_all(
        Document(
            source_type="article",
            source_id=article.source_id,
            article_num=article.article_num,
            title=article.title,
            hierarchy_path=article.hierarchy_path,
            url=article.url,
            valid_from=article.valid_from,
            chunks=[
                Chunk(
                    chunk_index=0,
                    content=content,
                    embedding=vector,
                    embedding_model=embedder.model_name,
                )
            ],
        )
        for article, content, vector in zip(articles, texts, vectors, strict=True)
    )
    await session.flush()
