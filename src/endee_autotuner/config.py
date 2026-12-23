"""Settings read from the environment or a local .env file."""

import os
from dataclasses import dataclass, field

from dotenv import find_dotenv, load_dotenv

# Tried in order. Set GROQ_MODELS to use others.
DEFAULT_GROQ_MODELS = "openai/gpt-oss-120b,openai/gpt-oss-20b"


class ConfigError(Exception):
    """A required setting is missing."""


@dataclass(frozen=True)
class Settings:
    # repr=False keeps the token out of logs and tracebacks.
    endee_token: str = field(repr=False)
    endee_base_url: str | None = None


@dataclass(frozen=True)
class GroqSettings:
    api_key: str = field(repr=False)
    models: tuple[str, ...]


def load_groq_settings() -> GroqSettings | None:
    """Settings for written answers in the demo, or None when no key is set."""
    load_dotenv(find_dotenv(usecwd=True))
    key = os.getenv("GROQ_API_KEY", "").strip()
    models = os.getenv("GROQ_MODELS", "").strip() or DEFAULT_GROQ_MODELS
    return GroqSettings(key, tuple(m.strip() for m in models.split(","))) if key else None


def load_settings() -> Settings:
    load_dotenv(find_dotenv(usecwd=True))
    token = os.getenv("ENDEE_TOKEN", "").strip()
    if not token:
        raise ConfigError(
            "ENDEE_TOKEN is not set. Copy .env.example to .env and add the token "
            "from https://app.endee.io."
        )
    return Settings(token, os.getenv("ENDEE_BASE_URL", "").strip() or None)
