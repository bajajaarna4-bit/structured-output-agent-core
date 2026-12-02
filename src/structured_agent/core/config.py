"""Configuration settings via pydantic-settings and environment variables."""

import os
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_db_url() -> str:
    """Use /tmp on serverless platforms (e.g. Vercel) where /var/task is read-only."""
    if os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
        return "sqlite+aiosqlite:////tmp/validation_failures.db"
    return "sqlite+aiosqlite:///validation_failures.db"


class AgentSettings(BaseSettings):
    """Central configuration for structured agent, LLM providers, and failure store."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Provider & Model
    provider: Literal["openai", "anthropic", "mock"] = "mock"
    model_name: str = "gpt-4o"
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    openai_base_url: str | None = None

    # Model Generation Parameters
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, gt=0)

    # Retry & Self-Healing
    max_retries: int = Field(default=3, ge=1)
    initial_retry_delay: float = Field(default=0.5, ge=0.0)
    backoff_factor: float = Field(default=2.0, ge=1.0)
    strict_validation: bool = True
    max_steps: int = Field(default=10, ge=1, description="Maximum agent tool steps per run")

    # Failure Audit Store & Redaction
    db_url: str = Field(default_factory=_default_db_url)
    sampling_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    max_snippet_length: int = Field(default=500, gt=0)
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> AgentSettings:
    """Retrieve cached global AgentSettings."""
    return AgentSettings()
