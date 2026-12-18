"""Tests for granite_demo.factory."""

import pytest

from granite_demo.backend import BackendError
from granite_demo.config import load_settings
from granite_demo.factory import make_backend
from granite_demo.live import LiveBackend
from granite_demo.simulator import SimulatorBackend


def test_default_is_simulator():
    assert isinstance(make_backend(load_settings({})), SimulatorBackend)


def test_live_mode_builds_live_backend_when_configured():
    s = load_settings({"MODE": "live", "SWITCH_BASE_URL": "http://gpu/v1", "SWITCH_MODEL": "m"})
    assert isinstance(make_backend(s), LiveBackend)


def test_live_mode_without_endpoint_fails_clearly():
    with pytest.raises(BackendError, match="SWITCH_BASE_URL"):
        make_backend(load_settings({"MODE": "live"}))
