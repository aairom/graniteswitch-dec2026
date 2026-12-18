"""Tests for Docs/cuda-implementation/gs_cuda/preflight.py (no GPU needed: pure parsing and rules)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Docs" / "cuda-implementation"))

from gs_cuda import preflight  # noqa: E402
from gs_cuda.preflight import Gpu, evaluate, parse_nvidia_smi  # noqa: E402

PROFILES = {
    "small": {"tensor_parallel": 1, "min_vram_gb_per_gpu": 16},
    "pair": {"tensor_parallel": 2, "min_vram_gb_per_gpu": 48},
}


def gpu(name="NVIDIA H100", vram=80.0, cap=(9, 0), driver="580.82.07", index=0):
    return Gpu(index, name, vram, cap, driver)


def test_parse_nvidia_smi_reads_all_fields():
    gpus = parse_nvidia_smi("0, NVIDIA A100-SXM4-80GB, 81920, 8.0, 580.65.06\n1, NVIDIA A100-SXM4-80GB, 81920, 8.0, 580.65.06\n")
    assert len(gpus) == 2
    assert gpus[0].vram_gb == 80.0
    assert gpus[0].compute_capability == (8, 0)
    assert gpus[1].index == 1 and gpus[1].driver == "580.65.06"


def test_parse_nvidia_smi_rejects_malformed_line():
    with pytest.raises(ValueError):
        parse_nvidia_smi("0, only two fields")


def test_no_gpu_is_not_ok():
    v = evaluate([], "small", PROFILES)
    assert not v.ok and "No NVIDIA GPU" in v.reasons[0]


def test_pre_ampere_gpu_is_rejected_for_bfloat16():
    v = evaluate([gpu("Tesla T4", 16.0, (7, 5))], "small", PROFILES)
    assert not v.ok and "bfloat16" in v.reasons[0]


def test_insufficient_vram_is_rejected():
    v = evaluate([gpu("NVIDIA A10", 12.0, (8, 6))], "small", PROFILES)
    assert not v.ok and "16" in v.reasons[0]


def test_enough_gpus_are_required_for_tensor_parallelism():
    v = evaluate([gpu()], "pair", PROFILES)
    assert not v.ok and "needs 2 GPU" in v.reasons[0]


def test_capable_hopper_host_passes_without_warnings():
    v = evaluate([gpu()], "small", PROFILES)
    assert v.ok and not v.warnings


def test_ampere_passes_with_fa2_warning():
    v = evaluate([gpu("NVIDIA A100", 80.0, (8, 0))], "small", PROFILES)
    assert v.ok and any("FlashAttention 2" in w for w in v.warnings)


def test_old_driver_warns():
    v = evaluate([gpu(driver="535.54.03")], "small", PROFILES)
    assert v.ok and any("580" in w for w in v.warnings)


def test_mixed_models_warn_for_tensor_parallel():
    v = evaluate([gpu(vram=80, index=0), gpu(name="NVIDIA A100", vram=80, cap=(8, 0), index=1)], "pair", PROFILES)
    assert v.ok and any("Mixed GPU" in w for w in v.warnings)


def test_unknown_profile_raises():
    with pytest.raises(KeyError):
        evaluate([gpu()], "nope", PROFILES)


def test_verdict_serialises_compute_capability_as_text():
    d = evaluate([gpu()], "small", PROFILES).to_dict()
    assert d["gpus"][0]["compute_capability"] == "9.0"


def test_shipped_profiles_are_well_formed():
    profiles = preflight.load_profiles()
    assert {"3b-single-gpu", "8b-single-gpu", "30b-multi-gpu"} <= set(profiles)
    for spec in profiles.values():
        assert spec["tensor_parallel"] >= 1 and spec["min_vram_gb_per_gpu"] > 0
        assert 0 < spec["gpu_memory_utilization"] <= 1


def test_main_returns_1_when_no_gpu(monkeypatch, capsys):
    monkeypatch.setattr(preflight, "query_nvidia_smi", lambda: [])
    assert preflight.main(["--profile", "3b-single-gpu"]) == 1
    assert '"ok": false' in capsys.readouterr().out


def test_query_nvidia_smi_empty_without_binary(monkeypatch):
    monkeypatch.setattr(preflight.shutil, "which", lambda _: None)
    assert preflight.query_nvidia_smi() == []
