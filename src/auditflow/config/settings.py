"""Application configuration, LangSmith env wiring, and OS-keyring secret management."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

import keyring
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

KEYRING_SERVICE = "auditflow-agent"
_SECRET_KEYS = ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LANGSMITH_API_KEY")


class Settings(BaseSettings):
    """Runtime settings loaded from .env and environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: Literal["gemini", "openai", "anthropic"] = "gemini"
    llm_model: str = "gemini-2.5-flash"
    judge_model: str = "gemini-2.5-flash"

    gemini_api_key: str = ""
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "auditflow"

    database_url: str = ""
    sqlite_db_path: Path = Field(default=Path("./data/auditflow.db"))
    checkpoint_db_path: Path = Field(default=Path("./data/auditflow_checkpoints.db"))
    data_dir: Path = Field(default=Path("./data"))

    max_verify_retries: int = 2

    def ensure_dirs(self) -> None:
        """Create required local runtime directories."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "screenshots").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "reports").mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)

    def configure_langsmith(self) -> None:
        """Propagate LangSmith tracing flags to environment for LangChain/LangGraph."""
        if self.langsmith_tracing and get_secret("LANGSMITH_API_KEY"):
            os.environ["LANGSMITH_TRACING"] = "true"
            os.environ["LANGSMITH_API_KEY"] = get_secret("LANGSMITH_API_KEY")
            os.environ["LANGSMITH_PROJECT"] = self.langsmith_project


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    settings = Settings()
    settings.ensure_dirs()
    settings.configure_langsmith()
    return settings


def get_secret(name: str, default: str = "") -> str:
    """Resolve a secret from OS keyring first, then environment/.env."""
    try:
        kr_val = keyring.get_password(KEYRING_SERVICE, name)
        if kr_val:
            return kr_val
    except keyring.errors.KeyringError:
        pass

    env_val = os.getenv(name)
    if env_val:
        return env_val

    attr_val = getattr(Settings(), name.lower(), "")
    return attr_val or default


def set_secret(name: str, value: str) -> None:
    """Persist a secret in the OS credential manager."""
    keyring.set_password(KEYRING_SERVICE, name, value)


def redact_secrets(text: str) -> str:
    """Mask known secrets before writing logs."""
    masked = text
    for key in _SECRET_KEYS:
        val = get_secret(key)
        if val and len(val) > 6:
            masked = masked.replace(val, f"{val[:3]}***{val[-2:]}")
    return re.sub(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", r"\1***", masked)
