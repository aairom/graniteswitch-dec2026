"""Tests for the C++/CUDA sources in Docs/cuda-implementation.

* The shared expand math (header + reference_test.cpp) is compiled and RUN with the host C++ compiler.
* The .cu files get a host-side SYNTAX check with clang (CUDA stub header). That is not a CUDA build:
  real compilation and the GPU self-test need nvcc and an NVIDIA GPU.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parent.parent / "Docs" / "cuda-implementation"
CXX = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
CLANG = shutil.which("clang++")


def _env(tmp_path):
    env = dict(os.environ)
    env["TMPDIR"] = str(tmp_path)  # Apple's compiler shim wants a writable cache dir
    return env


def _run(cmd, tmp_path):
    return subprocess.run(cmd, capture_output=True, text=True, env=_env(tmp_path), check=False, timeout=120)


@pytest.mark.skipif(CXX is None, reason="no C++ compiler on PATH")
def test_cpu_reference_compiles_without_warnings_and_passes(tmp_path):
    exe = tmp_path / "reference_test"
    build = _run([CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{PKG / 'include'}", str(PKG / "tests" / "reference_test.cpp"), "-o", str(exe)], tmp_path)
    assert build.returncode == 0, build.stderr
    result = _run([str(exe)], tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "all checks passed" in result.stdout


@pytest.mark.skipif(CLANG is None, reason="clang++ not available")
@pytest.mark.parametrize("source", ["switched_expand.cu", "device_probe.cu", "selftest.cu"])
def test_cuda_sources_pass_host_side_syntax_check(source, tmp_path):
    cmd = [
        CLANG, "-x", "cuda", "--cuda-host-only", "-nocudainc", "-nocudalib", "-std=c++17", "-fsyntax-only",
        "-Wall", "-Wextra", "-include", str(PKG / "tests" / "stub" / "cuda_runtime.h"),
        f"-I{PKG / 'include'}", f"-I{PKG / 'tests' / 'stub'}", str(PKG / "src" / source),
    ]
    result = _run(cmd, tmp_path)
    if "CUDA" in result.stderr and "unknown argument" in result.stderr:
        pytest.skip("this clang has no CUDA frontend")
    assert result.returncode == 0, result.stderr


def test_every_cuda_source_is_registered_in_cmake():
    cmake = (PKG / "CMakeLists.txt").read_text(encoding="utf-8")
    for source in (PKG / "src").glob("*.cu"):
        assert f"src/{source.name}" in cmake, f"{source.name} is not built by CMakeLists.txt"
    assert "tests/reference_test.cpp" in cmake


def test_presets_reference_existing_binary_dirs_and_archs():
    import json

    presets = json.loads((PKG / "CMakePresets.json").read_text(encoding="utf-8"))
    names = {p["name"] for p in presets["configurePresets"]}
    assert {"cpu-only", "cuda-release", "cuda-native"} == names
    for p in presets["configurePresets"]:
        assert p["binaryDir"].startswith("${sourceDir}/_build/")  # _ prefix keeps build output out of git
    for kind in ("buildPresets", "testPresets"):
        assert {p["configurePreset"] for p in presets[kind]} == names
