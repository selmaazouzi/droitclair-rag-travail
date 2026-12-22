"""The ``articles`` and ``index_runs`` tables, and the async database engine.

No migrations: ``python -m ingestion.cli index`` recreates ``articles`` on every run and
adds one row to ``index_runs``, a history that is created once and then kept.
"""

from datetime import date, datetime
from functools import lru_cache

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, Date, DateTime, Float, Integer, Text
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


class IndexRun(Base):
    """One run of ``python -m ingestion.cli index``: what was loaded, with what, at what cost."""

    __tablename__ = "index_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    code_version: Mapped[date | None] = mapped_column(Date)  # Code du travail version used
    article_count: Mapped[int] = mapped_column(Integer)
    total_chars: Mapped[int] = mapped_column(Integer)  # text embedded, all articles
    embedding_model: Mapped[str] = mapped_column(Text)
    embedding_dim: Mapped[int] = mapped_column(Integer)  # numbers per vector
    vector_precision: Mapped[str] = mapped_column(Text)  # storage of each number: "float32"...
    device: Mapped[str] = mapped_column(Text)  # "mps", "cuda" or "cpu"
    vector_bytes: Mapped[int] = mapped_column(Integer)  # size of one stored vector
    article_bytes: Mapped[int] = mapped_column(Integer)  # average stored size per article
    table_bytes: Mapped[int] = mapped_column(BigInteger)  # whole articles table, with index
    embedding_s: Mapped[float] = mapped_column(Float)  # time spent embedding
    duration_s: Mapped[float] = mapped_column(Float)  # whole run, embedding included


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
