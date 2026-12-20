"""Helpers shared by the integration tests."""

import os
import subprocess
import sys
from datetime import date
from pathlib import Path

from ingestion.code_travail import Article

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_alembic(database_url: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Run the Alembic CLI exactly as a developer would, against the test database."""
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=REPO_ROOT,
        env={**os.environ, "DATABASE_URL": database_url},
        capture_output=True,
        text=True,
        check=False,
    )


def article(num: str, *paragraphs: str) -> Article:
    """A small test article; ``paragraphs`` defaults to one generic alinéa."""
    return Article(
        source_id=f"CID-{num}",
        article_num=num,
        hierarchy=("Partie législative",),
        url=f"https://www.legifrance.gouv.fr/codes/article_lc/ID-{num}",
        paragraphs=paragraphs or (f"Texte de l'article {num}.",),
        valid_from=date(2017, 9, 24),
    )
