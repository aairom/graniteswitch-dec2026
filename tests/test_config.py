"""Tests for granite_demo.config."""

import pytest

from granite_demo.config import ConfigError, load_settings


def test_defaults_are_simulator_and_scripted():
    s = load_settings({})
    assert (s.mode, s.frontier_mode, s.app_port) == ("simulator", "scripted", 8501)
    assert s.switch_api_key == "unused"


def test_inline_comments_are_stripped_and_values_read():
    s = load_settings({"MODE": "live # remote", "SWITCH_BASE_URL": "http://h/v1   # url", "SWITCH_MODEL": "m"})
    assert s.mode == "live" and s.switch_base_url == "http://h/v1" and s.switch_model == "m"


def test_empty_api_key_falls_back_to_unused():
    assert load_settings({"SWITCH_API_KEY": ""}).switch_api_key == "unused"


@pytest.mark.parametrize(
    "env",
    [{"MODE": "gpu"}, {"FRONTIER_MODE": "x"}, {"REQUEST_TIMEOUT": "abc"}, {"APP_PORT": "5000"}],
)
def test_invalid_config_raises(env):
    with pytest.raises(ConfigError):
        load_settings(env)
