"""Settings read from the environment or a local .env file."""

import os
from dataclasses import dataclass, field

from dotenv import find_dotenv, load_dotenv


class ConfigError(Exception):
    """A required setting is missing."""


@dataclass(frozen=True)
class Settings:
    # repr=False keeps the token out of logs and tracebacks.
    endee_token: str = field(repr=False)
    endee_base_url: str | None = None


def load_settings() -> Settings:
    load_dotenv(find_dotenv(usecwd=True))
    token = os.getenv("ENDEE_TOKEN", "").strip()
    if not token:
        raise ConfigError(
            "ENDEE_TOKEN is not set. Copy .env.example to .env and add the token "
            "from https://app.endee.io."
        )
    return Settings(token, os.getenv("ENDEE_BASE_URL", "").strip() or None)
