"""Dense (vector) retrieval with pgvector (ARCHITECTURE §10, step 4).

The question is compared with every article (no vector index, ARCHITECTURE §8).
"""

from dataclasses import dataclass
from datetime import date

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import Article


@dataclass(frozen=True, slots=True)
class Passage:
    article_num: str
    title: str
    url: str
    valid_from: date | None
    content: str
    score: float  # cosine similarity, higher is closer


async def dense_search(
    session: AsyncSession, query_vector: list[float], *, model_name: str, top_k: int
) -> list[Passage]:
    """The ``top_k`` articles closest to the query, among those embedded by ``model_name``.

    Vectors from different models are not comparable: articles embedded by another
    model are ignored.
    """
    distance = Article.embedding.cosine_distance(query_vector)
    rows = await session.execute(
        select(
            Article.article_num,
            Article.title,
            Article.url,
            Article.valid_from,
            Article.content,
            (1 - distance).label("score"),
        )
        .where(Article.embedding_model == model_name)
        .order_by(distance)
        .limit(top_k)
    )
    return [
        Passage(
            article_num=row.article_num,
            title=row.title,
            url=row.url,
            valid_from=row.valid_from,
            content=row.content,
            score=float(row.score),
        )
        for row in rows
    ]
