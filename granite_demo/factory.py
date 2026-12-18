"""Backend factory: choose the simulator or the live Granite Switch server from settings."""

from __future__ import annotations

from .backend import SwitchBackend
from .config import Settings
from .live import LiveBackend
from .simulator import SimulatorBackend


def make_backend(settings: Settings) -> SwitchBackend:
    """Return the backend selected by ``MODE`` (``simulator`` or ``live``)."""
    if settings.mode == "live":
        return LiveBackend(settings)
    return SimulatorBackend()
