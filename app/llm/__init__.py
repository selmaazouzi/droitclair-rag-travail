"""LLM clients behind one interface; ``create_llm_client`` builds the configured one."""

from app.config import Settings
from app.llm.base import ChatMessage, LLMChunk, LLMClient, LLMError, Usage
from app.llm.openai_compat import OpenAICompatibleClient

__all__ = ["ChatMessage", "LLMChunk", "LLMClient", "LLMError", "Usage", "create_llm_client"]


def create_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_api_key is None:
        raise LLMError("LLM_API_KEY is not set in .env.")
    return OpenAICompatibleClient(
        api_key=settings.llm_api_key.get_secret_value(),
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        timeout_s=settings.llm_timeout_s,
    )
