"""FastAPI application: POST /chat (app/chat.py) and GET /health.

Run locally with: uv run uvicorn app.main:app --reload
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response, status
from sqlalchemy import text

from app import chat
from app.db import dispose_engine, get_sessionmaker


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    yield
    await dispose_engine()


async def health(response: Response) -> dict[str, str]:
    """200 if the database answers, 503 otherwise."""
    try:
        async with get_sessionmaker()() as session:
            await session.execute(text("SELECT 1"))
    except Exception:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "error"}
    return {"status": "ok"}


def create_app() -> FastAPI:
    app = FastAPI(
        title="DroitClair — Code du travail",
        description=(
            "Assistant d'information juridique sur le contrat de travail en droit français."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_api_route("/health", health, methods=["GET"], tags=["health"])
    app.include_router(chat.router)
    return app


app = create_app()
