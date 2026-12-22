"""Ingestion commands:

    python -m ingestion.cli fetch [--date YYYY-MM-DD]   # Légifrance API -> data/
    python -m ingestion.cli index                       # data/ -> vectors -> PostgreSQL

Only `fetch` uses the network. Each `index` run is recorded in the `index_runs` table
and in `index_runs.json`, next to `toc.json`.
"""

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence
from datetime import UTC, date, datetime

from app.config import get_settings
from app.db import dispose_engine, get_sessionmaker
from app.embeddings import SentenceTransformerEmbedder
from ingestion.code_travail import download_code_travail, load_code_travail, snapshot_dir
from ingestion.index import append_to_history, rebuild_index
from ingestion.legifrance import LegifranceClient


async def fetch(on: date) -> int:
    settings = get_settings()
    dest = snapshot_dir(settings.data_dir)
    async with LegifranceClient.from_settings(settings) as client:
        downloaded = await download_code_travail(client, dest, on=on)
    print(f"Articles in force on {on} saved in {dest} ({downloaded} downloaded)")
    return 0


async def index() -> int:
    settings = get_settings()
    folder = snapshot_dir(settings.data_dir)
    snapshot = load_code_travail(folder)
    embedder = SentenceTransformerEmbedder(
        settings.embedding_model,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
    )
    try:
        async with get_sessionmaker()() as session, session.begin():
            run = await rebuild_index(
                session, snapshot.articles, embedder, code_version=snapshot.code_version
            )
    finally:
        await dispose_engine()
    history = append_to_history(folder, run)  # only once the index is committed
    print(
        f"Run {run.id}: {run.article_count} articles (Code du travail version of "
        f"{run.code_version}) indexed with {run.embedding_model} on {run.device}\n"
        f"  vectors: {run.embedding_dim} numbers in {run.vector_precision}, "
        f"{run.vector_bytes} bytes each\n"
        f"  storage: {run.article_bytes / 1024:.1f} KB per article, "
        f"{run.table_bytes / 1024**2:.1f} MB in total\n"
        f"  time:    {run.duration_s:.0f} s, of which {run.embedding_s:.0f} s embedding\n"
        f"  history: table index_runs and {history}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ingestion.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch", help="download the articles into data/")
    fetch_parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=None,
        help="version of the texts in force on this date (default: today)",
    )
    commands.add_parser("index", help="rebuild the index from data/ (local embedding model)")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.command == "fetch":
        return asyncio.run(fetch(args.date or datetime.now(UTC).date()))
    return asyncio.run(index())


if __name__ == "__main__":
    sys.exit(main())
