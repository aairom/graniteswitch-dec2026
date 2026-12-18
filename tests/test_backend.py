"""Tests for granite_demo.backend (the abstract contract)."""

import pytest

from granite_demo.backend import BackendError, SwitchBackend
from granite_demo.simulator import SimulatorBackend


def test_abstract_backend_cannot_be_instantiated():
    with pytest.raises(TypeError):
        SwitchBackend()


def test_backend_error_is_runtime_error():
    assert issubclass(BackendError, RuntimeError)


def test_simulator_implements_every_abstract_method():
    assert not SwitchBackend.__abstractmethods__ - set(dir(SimulatorBackend))
    assert SimulatorBackend().simulated is True
