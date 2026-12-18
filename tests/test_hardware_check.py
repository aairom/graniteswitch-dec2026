"""Tests for scripts/hardware-check.sh (JSON report and verdict logic)."""
import json
import os
import stat
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "hardware-check.sh"


def _run(tmp_path, nvidia_smi_output=None, min_vram="24"):
    """Run the script with a PATH that optionally contains a fake nvidia-smi."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    if nvidia_smi_output is not None:
        fake = bin_dir / "nvidia-smi"
        fake.write_text(f"#!/bin/sh\necho '{nvidia_smi_output}'\n")
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin:/usr/sbin:/sbin", "MIN_VRAM_GB": min_vram}
    proc = subprocess.run(
        ["bash", str(SCRIPT)], capture_output=True, text=True, env=env, check=False
    )
    json_text = proc.stdout.split("\n\n")[0]
    return proc, json.loads(json_text)


def test_script_is_executable():
    assert os.access(SCRIPT, os.X_OK)


def test_no_nvidia_gpu_is_not_capable(tmp_path):
    proc, report = _run(tmp_path)
    assert report["nvidia_gpu"] is False
    assert report["verdict"] == "not_capable"
    assert proc.returncode == 1
    assert "Recommendation:" in proc.stdout


def test_small_gpu_is_limited(tmp_path):
    proc, report = _run(tmp_path, "NVIDIA T4, 535.54, 16384")
    assert report["nvidia_gpu"] is True
    assert report["vram_gb"] == 16
    assert report["verdict"] == "limited"
    assert proc.returncode == 1


def test_large_gpu_is_capable(tmp_path):
    proc, report = _run(tmp_path, "NVIDIA A100, 535.54, 81920")
    assert report["gpu_name"] == "NVIDIA A100"
    assert report["gpu_driver"] == "535.54"
    assert report["verdict"] == "capable"
    assert proc.returncode == 0


def test_threshold_is_configurable(tmp_path):
    _, report = _run(tmp_path, "NVIDIA T4, 535.54, 16384", min_vram="8")
    assert report["verdict"] == "capable"
