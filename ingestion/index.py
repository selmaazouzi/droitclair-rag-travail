"""Rebuild the index from scratch: embed every article, then replace the whole index
in one transaction (ARCHITECTURE §9.4).

The API keeps answering from the previous index until the transaction commits.
"""

import asyncio
import logging
from collections.abc import Sequence

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import EMBEDDING_DIM, Chunk, Document
from app.embeddings import Embedder
from ingestion.code_travail import Article

logger = logging.getLogger(__name__)


async def rebuild_index(
    session: AsyncSession, articles: Sequence[Article], embedder: Embedder
) -> None:
    """Replace every document and chunk with ``articles``. Does not commit."""
    if embedder.dimension != EMBEDDING_DIM:
        raise ValueError(
            f"{embedder.model_name} produces {embedder.dimension}-dimensional vectors, "
            f"the database expects {EMBEDDING_DIM}."
        )
    texts = [article.text for article in articles]
    logger.info("Embedding %d articles with %s", len(texts), embedder.model_name)
    vectors = await asyncio.to_thread(embedder.embed_documents, texts)

    await session.execute(delete(Document))  # chunks follow (ON DELETE CASCADE)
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
                    content=text,
                    embedding=vector,
                    embedding_model=embedder.model_name,
                )
            ],
        )
        for article, text, vector in zip(articles, texts, vectors, strict=True)
    )
    await session.flush()
