"""Tests for Docs/cuda-implementation/gs_cuda/serve_plan.py."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Docs" / "cuda-implementation"))

from gs_cuda import serve_plan  # noqa: E402
from gs_cuda.serve_plan import build_command, render  # noqa: E402


def flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_single_gpu_command_has_required_flags():
    cmd = build_command("8b-single-gpu")
    assert cmd[:3] == ["python", "-m", "vllm.entrypoints.openai.api_server"]
    assert flag(cmd, "--dtype") == "bfloat16"
    assert flag(cmd, "--logprobs-mode") == "raw_logprobs"
    assert flag(cmd, "--max-model-len") == "8192"
    assert "--tensor-parallel-size" not in cmd


def test_default_binds_loopback_only():
    assert flag(build_command("8b-single-gpu"), "--host") == "127.0.0.1"


def test_multi_gpu_profile_sets_tensor_parallel():
    cmd = build_command("30b-multi-gpu", model="./my-granite-switch")
    assert flag(cmd, "--tensor-parallel-size") == "2"
    assert flag(cmd, "--model") == "./my-granite-switch"


def test_profile_without_default_checkpoint_needs_model():
    with pytest.raises(ValueError, match="--model"):
        build_command("3b-single-gpu")


def test_model_override_wins():
    assert flag(build_command("8b-single-gpu", model="/models/x"), "--model") == "/models/x"


@pytest.mark.parametrize("port", [0, 70000, 5000])
def test_invalid_or_reserved_ports_rejected(port):
    with pytest.raises(ValueError):
        build_command("8b-single-gpu", port=port)


def test_unknown_profile_rejected():
    with pytest.raises(KeyError):
        build_command("nope")


def test_render_puts_each_flag_on_its_own_line_and_quotes():
    text = render(["python", "-m", "mod", "--model", "a b", "--port", "8000"])
    assert text.splitlines()[0].endswith("\\")
    assert "--model 'a b'" in text
    assert text.count("\n") == 2  # three lines: command, --model, --port


def test_main_prints_plan(capsys):
    assert serve_plan.main(["--profile", "8b-single-gpu", "--port", "8123"]) == 0
    out = capsys.readouterr().out
    assert "--port 8123" in out and "raw_logprobs" in out


def test_main_reports_errors_with_exit_2(capsys):
    assert serve_plan.main(["--profile", "3b-single-gpu"]) == 2
    assert "error:" in capsys.readouterr().err


def test_main_run_replaces_process(monkeypatch):
    seen = {}
    import os

    monkeypatch.setattr(os, "execvp", lambda exe, argv: seen.update(exe=exe, argv=argv))
    serve_plan.main(["--profile", "8b-single-gpu", "--run"])
    assert seen["exe"] == "python" and "--dtype" in seen["argv"]
