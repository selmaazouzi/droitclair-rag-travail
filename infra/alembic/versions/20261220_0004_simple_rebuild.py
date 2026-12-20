"""Simple ingestion: the index is rebuilt from scratch, chunks are stored with their vector.

Drops what only the incremental sync needed (``documents.content_hash``, the
``ingestion_runs`` table) and makes ``chunks.embedding`` and ``embedding_model``
required again. Chunks without a vector are deleted: rebuild the index with
``python -m ingestion.cli index`` (ARCHITECTURE §9).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-20
"""

from collections.abc import Sequence

import pgvector.sqlalchemy
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

EMBEDDING_DIM = 1024


def upgrade() -> None:
    op.drop_table("ingestion_runs")
    op.drop_column("documents", "content_hash")
    op.execute("DELETE FROM chunks WHERE embedding IS NULL OR embedding_model IS NULL")
    op.alter_column(
        "chunks",
        "embedding",
        existing_type=pgvector.sqlalchemy.Vector(EMBEDDING_DIM),
        nullable=False,
    )
    op.alter_column("chunks", "embedding_model", existing_type=sa.Text(), nullable=False)


def downgrade() -> None:
    op.alter_column("chunks", "embedding_model", existing_type=sa.Text(), nullable=True)
    op.alter_column(
        "chunks",
        "embedding",
        existing_type=pgvector.sqlalchemy.Vector(EMBEDDING_DIM),
        nullable=True,
    )
    op.add_column(
        "documents",
        sa.Column("content_hash", sa.Text(), nullable=False, server_default=""),
    )
    op.alter_column("documents", "content_hash", server_default=None)
    op.create_table(
        "ingestion_runs",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("docs_added", sa.Integer()),
        sa.Column("docs_updated", sa.Integer()),
        sa.Column("docs_removed", sa.Integer()),
        sa.Column("docs_unchanged", sa.Integer()),
        sa.Column("index_version", sa.Text()),
    )
