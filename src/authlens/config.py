"""Typed settings loaded from a YAML config plus environment variables / .env.

Precedence for API keys: process environment, then the .env file.
All relative paths are resolved against the repo root, never the current directory.
"""

import os
from pathlib import Path

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, SecretStr, field_validator

# src/authlens/config.py -> repo root. Assumes an editable install (pip install -e .).
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
DEFAULT_ENV_PATH = REPO_ROOT / ".env"

API_KEY_NAMES = ("GEMINI_API_KEY", "GROQ_API_KEY", "HF_TOKEN")


class MissingKeyError(RuntimeError):
    """Raised when an API key is requested but not configured."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Paths(_StrictModel):
    data_raw: Path
    data_interim: Path
    data_processed: Path
    cache: Path

    @field_validator("*")
    @classmethod
    def _resolve_from_repo_root(cls, value: Path) -> Path:
        # Joining with an absolute path returns that path unchanged.
        return (REPO_ROOT / value).resolve()


class Models(_StrictModel):
    gemini: str
    groq: str


class ProviderLimits(_StrictModel):
    rpm: float
    tpm: int | None = None
    max_output_tokens: int = 4096
    reasoning_effort: str | None = None  # Groq reasoning models
    thinking_level: str | None = None  # Gemini


class Settings(_StrictModel):
    seed: int
    paths: Paths
    models: Models
    llm: dict[str, ProviderLimits] = {}
    api_keys: dict[str, SecretStr]

    def has_key(self, name: str) -> bool:
        return name in self.api_keys

    def require_key(self, name: str) -> str:
        """Return the secret value of `name`, or raise MissingKeyError naming it."""
        if name not in self.api_keys:
            raise MissingKeyError(
                f"{name} is not set. Add it to {DEFAULT_ENV_PATH} or set it as an "
                "environment variable (see .env.example)."
            )
        return self.api_keys[name].get_secret_value()


def get_settings(
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    env_path: Path | str = DEFAULT_ENV_PATH,
) -> Settings:
    """Load and validate settings. Does not require any API key to be present."""
    config_path = REPO_ROOT / config_path
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {config_path} must contain a YAML mapping.")

    # utf-8-sig tolerates the BOM that Windows PowerShell 5.1 adds to files.
    file_env = dotenv_values(REPO_ROOT / env_path, encoding="utf-8-sig")
    api_keys = {}
    for name in API_KEY_NAMES:
        value = (os.environ.get(name) or file_env.get(name) or "").strip()
        if value:
            api_keys[name] = SecretStr(value)

    return Settings(**raw, api_keys=api_keys)
