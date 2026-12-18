"""Configuration loaded from environment variables / ``.env`` (no hard-coded endpoints or keys)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Optional

from dotenv import load_dotenv

SWITCH_MODES = ("simulator", "live")
FRONTIER_MODES = ("scripted", "openai")


class ConfigError(ValueError):
    """Raised when the configuration is invalid or incomplete."""


@dataclass(frozen=True)
class Settings:
    mode: str = "simulator"
    switch_base_url: str = ""
    switch_model: str = ""
    switch_api_key: str = "unused"
    frontier_mode: str = "scripted"
    frontier_base_url: str = ""
    frontier_model: str = ""
    frontier_api_key: str = ""
    request_timeout: float = 60.0
    app_port: int = 8501


def load_settings(env: Optional[Mapping[str, str]] = None) -> Settings:
    """Build :class:`Settings`. Pass ``env`` in tests; otherwise ``.env`` and ``os.environ`` are used."""
    if env is None:
        load_dotenv()
        env = os.environ

    def get(key: str, default: str = "") -> str:
        # Strip inline "# comment" text that .env.example files commonly carry.
        return env.get(key, default).split(" #")[0].strip()

    mode = get("MODE", "simulator").lower()
    frontier_mode = get("FRONTIER_MODE", "scripted").lower()
    if mode not in SWITCH_MODES:
        raise ConfigError(f"MODE must be one of {SWITCH_MODES}, got {mode!r}")
    if frontier_mode not in FRONTIER_MODES:
        raise ConfigError(f"FRONTIER_MODE must be one of {FRONTIER_MODES}, got {frontier_mode!r}")
    try:
        timeout = float(get("REQUEST_TIMEOUT", "60"))
        port = int(get("APP_PORT", "8501"))
    except ValueError as exc:
        raise ConfigError(f"REQUEST_TIMEOUT / APP_PORT must be numeric: {exc}") from exc
    if port == 5000:
        raise ConfigError("APP_PORT 5000 is reserved by AirDrop on macOS; choose another port")

    return Settings(
        mode=mode,
        switch_base_url=get("SWITCH_BASE_URL"),
        switch_model=get("SWITCH_MODEL"),
        switch_api_key=get("SWITCH_API_KEY", "unused") or "unused",
        frontier_mode=frontier_mode,
        frontier_base_url=get("FRONTIER_BASE_URL"),
        frontier_model=get("FRONTIER_MODEL"),
        frontier_api_key=get("FRONTIER_API_KEY"),
        request_timeout=timeout,
        app_port=port,
    )
