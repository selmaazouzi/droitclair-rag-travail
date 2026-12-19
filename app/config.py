"""Application settings, read from environment variables (and `.env` in development).

Every tunable of the pipeline lives here so that evaluation runs can compare
configurations without code changes (see docs/ARCHITECTURE.md §15).
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,  # `KEY=` in .env means "not set", not an empty value
    )

    # --- Database ---
    database_url: str = "postgresql+psycopg://chatbot:chatbot@localhost:5433/chatbot"

    # --- Légifrance API (PISTE) — production by default; sandbox data differ from production ---
    legifrance_api_url: str = "https://api.piste.gouv.fr/dila/legifrance/lf-engine-app"
    legifrance_oauth_url: str = "https://oauth.piste.gouv.fr"
    legifrance_client_id: str | None = None
    legifrance_client_secret: SecretStr | None = None

    # --- Ingestion ---
    data_dir: Path = Path("data")  # raw source snapshots written by `ingestion.cli fetch`
    # Split chunks above this many tokens (by alinéa). None: one article = one chunk.
    chunk_max_tokens: int | None = Field(default=None, ge=1)

    # --- LLM ---
    # Any OpenAI-compatible API (/chat/completions). Default: OpenRouter, one key for
    # many hosted models, which also reports the cost of each call.
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: SecretStr | None = None
    llm_model: str = "mistralai/mistral-small-3.2-24b-instruct"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_timeout_s: float = Field(default=300.0, gt=0)

    # --- Retrieval models ---
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str | None = None  # None: auto (Apple GPU "mps", "cuda" or "cpu")
    embedding_batch_size: int = Field(default=16, ge=1)

    # --- Retrieval parameters ---
    rerank_top_n: int = Field(default=6, ge=1)  # passages given to the LLM

    # --- Prompts ---
    prompt_system_version: str = "system_v1"


@lru_cache
def get_settings() -> Settings:
    return Settings()
