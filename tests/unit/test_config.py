from pathlib import Path

import pytest

from app.config import Settings


def test_defaults_match_architecture() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.llm_base_url == "https://openrouter.ai/api/v1"
    assert settings.llm_model == "mistralai/mistral-small-3.2-24b-instruct"
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.rerank_top_n == 6
    assert settings.prompt_system_version == "system_v1"


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "mistralai/mistral-medium-3")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.5")
    monkeypatch.setenv("RERANK_TOP_N", "4")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.llm_model == "mistralai/mistral-medium-3"
    assert settings.llm_temperature == 0.5
    assert settings.rerank_top_n == 4


def test_secrets_are_not_leaked_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-very-secret")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert "sk-very-secret" not in repr(settings)
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "sk-very-secret"


def test_empty_values_mean_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    # .env.example ships keys with empty values, e.g. `CHUNK_MAX_TOKENS=`.
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "")
    monkeypatch.setenv("LLM_API_KEY", "")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.chunk_max_tokens is None
    assert settings.llm_api_key is None


def test_chunk_max_tokens_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "800")
    assert Settings(_env_file=None).chunk_max_tokens == 800  # type: ignore[call-arg]


def test_hf_cache_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.embeddings import is_in_hf_cache

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert not is_in_hf_cache("BAAI/bge-m3")
    (tmp_path / "models--BAAI--bge-m3" / "snapshots" / "abc123").mkdir(parents=True)
    assert is_in_hf_cache("BAAI/bge-m3")
