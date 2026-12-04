"""LLM provider factory supporting Gemini, OpenAI, and Anthropic."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from job_applier.config.settings import get_secret, get_settings


def get_chat_model(
    model_override: str | None = None,
    provider_override: str | None = None,
    temperature: float = 0.1,
) -> BaseChatModel:
    """Instantiate a LangChain chat model using keyring/.env credentials."""
    settings = get_settings()
    provider = provider_override or settings.llm_provider
    model = model_override or settings.llm_model

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = get_secret("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not configured in .env or OS keyring.")
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        api_key = get_secret("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not configured in .env or OS keyring.")
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            temperature=temperature,
        )

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        api_key = get_secret("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is not configured in .env or OS keyring.")
        return ChatAnthropic(
            model=model,
            api_key=api_key,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")
