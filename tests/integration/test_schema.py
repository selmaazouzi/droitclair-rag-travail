"""The ORM models (app/db/models.py) match the schema built by the Alembic migrations."""

from tests.integration.helpers import run_alembic


def test_orm_models_match_migrations(migrated_database: str) -> None:
    result = run_alembic(migrated_database, "check")
    assert result.returncode == 0, result.stdout + result.stderr
