"""Tests for cli (runs on the offline simulator)."""

import json

import pytest

import cli


@pytest.fixture(autouse=True)
def offline_env(monkeypatch):
    for key in ["MODE", "FRONTIER_MODE", "SWITCH_BASE_URL", "SWITCH_MODEL", "FRONTIER_BASE_URL", "FRONTIER_MODEL"]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("granite_demo.config.load_dotenv", lambda *a, **k: None)  # ignore a developer's real .env


@pytest.fixture
def tmp_root(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    return tmp_path


def test_cli_all_writes_timestamped_output(tmp_root, capsys):
    assert cli.main(["all"]) == 0
    out = capsys.readouterr().out
    assert "[SIMULATED]" in out and "Demo A" in out and "Demo B" in out and "Demo C" in out
    files = list((tmp_root / "output").glob("*_all.json"))
    assert len(files) == 1
    data = json.loads(files[0].read_text())
    assert data["simulated"] is True and data["route"]["accuracy"] == 1.0 and len(data["agent"]["traces"]) == 3


@pytest.mark.parametrize("cmd", ["route", "adapter", "agent"])
def test_cli_single_commands_no_save(cmd, tmp_root):
    assert cli.main([cmd, "--no-save"]) == 0
    assert not (tmp_root / "output").exists()


def test_cli_single_agent_scenario_reads_input_folder(tmp_root, capsys):
    (tmp_root / "input").mkdir()
    (tmp_root / "input" / "doc.txt").write_text("Mars has two moons, Phobos and Deimos.")
    assert cli.main(["agent", "--scenario", "unanswerable", "--no-save"]) == 0
    assert "[unanswerable]" in capsys.readouterr().out


def test_cli_reports_config_and_backend_errors(monkeypatch, capsys):
    monkeypatch.setenv("MODE", "bogus")
    assert cli.main(["route", "--no-save"]) == 2
    monkeypatch.setenv("MODE", "live")  # live without URL/model
    assert cli.main(["route", "--no-save"]) == 2
    assert "error:" in capsys.readouterr().err


def test_banner_texts():
    from granite_demo.simulator import SimulatorBackend

    assert "[SIMULATED]" in cli.banner(SimulatorBackend())
