"""Database: the ``articles`` table (docs/ARCHITECTURE.md §8) and the async engine.

There are no migrations: the table is recreated from the local snapshot by
``python -m ingestion.cli index`` (``ingestion.index.recreate_tables``).
"""

from datetime import date
from functools import lru_cache

from pgvector.sqlalchemy import Vector
from sqlalchemy import Date, Text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.config import get_settings

EMBEDDING_DIM = 1024
"""Dimension of BAAI/bge-m3 dense embeddings."""


class Base(DeclarativeBase):
    pass


class Article(Base):
    """One article of the Code du travail, as indexed: one article = one passage."""

    __tablename__ = "articles"

    source_id: Mapped[str] = mapped_column(Text, primary_key=True)  # stable Légifrance cid
    article_num: Mapped[str] = mapped_column(Text)  # e.g. "L1237-19"
    title: Mapped[str] = mapped_column(Text)  # e.g. "Article L1237-19"
    url: Mapped[str] = mapped_column(Text)
    valid_from: Mapped[date | None] = mapped_column(Date)
    content: Mapped[str] = mapped_column(Text)  # indexed text: header, alinéas, nota
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
    embedding_model: Mapped[str] = mapped_column(Text)  # model that produced the vector


@lru_cache
def get_engine() -> AsyncEngine:
    return create_async_engine(get_settings().database_url, pool_pre_ping=True)


@lru_cache
def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_engine(), expire_on_commit=False)


async def dispose_engine() -> None:
    if get_engine.cache_info().currsize:
        await get_engine().dispose()
        get_engine.cache_clear()
        get_sessionmaker.cache_clear()
