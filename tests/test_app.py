"""Tests for app.py (Streamlit, headless AppTest on the offline simulator)."""

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def offline_env(monkeypatch):
    for key in ["MODE", "FRONTIER_MODE", "SWITCH_BASE_URL", "SWITCH_MODEL", "FRONTIER_BASE_URL", "FRONTIER_MODEL"]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("granite_demo.config.load_dotenv", lambda *a, **k: None)


def test_streamlit_app_runs_and_all_buttons_work():
    from streamlit.testing.v1 import AppTest

    os.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception and at.warning  # SIMULATED banner is shown
    for button in at.button:
        button.click()
    at.run()
    assert not at.exception and not at.error


def test_streamlit_app_shows_config_error_for_bad_mode(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("MODE", "bogus")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert at.error and "Configuration problem" in at.error[0].value
