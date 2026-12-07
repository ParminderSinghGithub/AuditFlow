"""Application configuration and OS-keyring-backed secret management."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

import keyring
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

KEYRING_SERVICE = "job-applier-agent"

_SECRET_KEYS = (
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "LANGSMITH_API_KEY",
    "CONTACTOUT_API_KEY",
)


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["gemini", "openai", "anthropic"] = "gemini"
    llm_model: str = "gemini-2.5-flash"
    judge_model: str = "gemini-3.8-flash"

    gemini_api_key: str = ""
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "job-applier-agent"

    pdflatex_bin: str = "pdflatex"
    data_dir: Path = Field(default=Path("./data"))
    master_latex_dir: Path = Field(default=Path("./data/master_latex"))
    saved_resumes_dir: Path = Field(default=Path("./data/resumes"))
    database_path: Path = Field(default=Path("./data/state.db"))
    checkpoint_db_path: Path = Field(default=Path("./data/checkpoints.db"))

    role_level: Literal["intern", "fulltime", "all"] = "intern"
    max_tailor_retries: int = 2
    daily_outreach_limit: int = 15

    def ensure_dirs(self) -> None:
        """Create required local runtime directories if missing."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.master_latex_dir.mkdir(parents=True, exist_ok=True)
        self.saved_resumes_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "builds").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "screenshots").mkdir(parents=True, exist_ok=True)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    settings = Settings()
    settings.ensure_dirs()
    return settings


def get_secret(name: str, default: str = "") -> str:
    """Resolve a secret from OS keyring first, then environment/.env."""
    try:
        kr_val = keyring.get_password(KEYRING_SERVICE, name)
        if kr_val:
            return kr_val
    except keyring.errors.KeyringError:
        # Headless or CI environments may not have a keyring backend.
        pass

    env_val = os.getenv(name)
    if env_val:
        return env_val

    settings = get_settings()
    attr_val = getattr(settings, name.lower(), "")
    return attr_val or default


def set_secret(name: str, value: str) -> None:
    """Persist a secret in the OS credential manager."""
    keyring.set_password(KEYRING_SERVICE, name, value)


def redact_secrets(text: str) -> str:
    """Mask any known secret values before writing logs or traces."""
    masked = text
    for key in _SECRET_KEYS:
        val = get_secret(key)
        if val and len(val) > 6:
            masked = masked.replace(val, f"{val[:3]}***{val[-2:]}")
    masked = re.sub(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", r"\1***", masked)
    return masked
