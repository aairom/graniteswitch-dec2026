"""GPU preflight: can this host serve Granite Switch with vLLM?

The checks encode requirements documented by the Granite Switch repository and by NVIDIA:

* an NVIDIA GPU with bfloat16 support (compute capability >= 8.0),
* enough VRAM for the chosen base model plus KV cache (see ``profiles.json``),
* a driver new enough for CUDA 13 builds of vLLM (>= 580, per NVIDIA's minor-version compatibility table),
* the Granite Switch vLLM extra pins ``vllm>=0.26,<0.33``.

``parse_nvidia_smi`` and ``evaluate`` are pure functions so they can be unit-tested without a GPU;
only ``query_nvidia_smi`` talks to the machine.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

MIN_COMPUTE_CAPABILITY = (8, 0)  # bfloat16 tensor cores
MIN_DRIVER_MAJOR = 580  # CUDA 13.x minor-version compatibility floor
PROFILES_PATH = Path(__file__).resolve().parent.parent / "profiles.json"


@dataclass(frozen=True)
class Gpu:
    index: int
    name: str
    vram_gb: float
    compute_capability: tuple[int, int]
    driver: str


@dataclass
class Verdict:
    ok: bool
    profile: Optional[str]
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    gpus: list[Gpu] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["gpus"] = [{**asdict(g), "compute_capability": f"{g.compute_capability[0]}.{g.compute_capability[1]}"} for g in self.gpus]
        return data


def load_profiles(path: Path = PROFILES_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["profiles"]


def parse_nvidia_smi(csv_text: str) -> list[Gpu]:
    """Parse ``nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv,noheader,nounits``."""
    gpus: list[Gpu] = []
    for line in csv_text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            raise ValueError(f"unexpected nvidia-smi line: {line!r}")
        index, name, mem_mib, cap, driver = parts
        major, _, minor = cap.partition(".")
        gpus.append(Gpu(int(index), name, round(float(mem_mib) / 1024, 1), (int(major), int(minor or 0)), driver))
    return gpus


def query_nvidia_smi() -> list[Gpu]:
    """Return the visible GPUs; an empty list when nvidia-smi is missing or reports none."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    out = subprocess.run(
        [exe, "--query-gpu=index,name,memory.total,compute_cap,driver_version", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    if out.returncode != 0 or not out.stdout.strip():
        return []
    return parse_nvidia_smi(out.stdout)


def evaluate(gpus: list[Gpu], profile: str, profiles: Optional[dict] = None) -> Verdict:
    """Decide whether ``gpus`` can run ``profile`` (a key of ``profiles.json``)."""
    profiles = profiles if profiles is not None else load_profiles()
    if profile not in profiles:
        raise KeyError(f"unknown profile {profile!r}; choose from {sorted(profiles)}")
    spec = profiles[profile]
    verdict = Verdict(ok=False, profile=profile, gpus=list(gpus))

    if not gpus:
        verdict.reasons.append("No NVIDIA GPU detected (nvidia-smi missing or empty). vLLM Granite Switch needs CUDA.")
        return verdict

    needed = spec["tensor_parallel"]
    usable = [g for g in gpus if g.compute_capability >= MIN_COMPUTE_CAPABILITY]
    if len(usable) < needed:
        verdict.reasons.append(
            f"Profile {profile} needs {needed} GPU(s) with compute capability >= "
            f"{MIN_COMPUTE_CAPABILITY[0]}.{MIN_COMPUTE_CAPABILITY[1]} (bfloat16); found {len(usable)}."
        )
        return verdict

    chosen = usable[:needed]
    smallest = min(g.vram_gb for g in chosen)
    if smallest < spec["min_vram_gb_per_gpu"]:
        verdict.reasons.append(
            f"Profile {profile} needs >= {spec['min_vram_gb_per_gpu']} GB per GPU; the smallest selected GPU has {smallest} GB."
        )
        return verdict

    try:
        driver_major = int(chosen[0].driver.split(".")[0])
    except ValueError:
        driver_major = 0
    if driver_major < MIN_DRIVER_MAJOR:
        verdict.warnings.append(
            f"Driver {chosen[0].driver} is older than {MIN_DRIVER_MAJOR}; CUDA 13 builds of vLLM may fail to start. "
            "Upgrade the driver or use a CUDA 12.x vLLM image."
        )

    if any(g.compute_capability < (9, 0) for g in chosen):
        verdict.warnings.append(
            "GPU is not Hopper (compute capability < 9.0): vLLM uses FlashAttention 2 instead of FA3; "
            "Granite Switch's FA3 CUDA-graph scheduling paths are not exercised."
        )
    if len({g.name for g in chosen}) > 1:
        verdict.warnings.append("Mixed GPU models selected for tensor parallelism; use identical GPUs for predictable speed.")

    verdict.ok = True
    return verdict


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check whether this host can serve Granite Switch with vLLM")
    parser.add_argument("--profile", default="8b-single-gpu", help="profile name from profiles.json")
    args = parser.parse_args(argv)
    verdict = evaluate(query_nvidia_smi(), args.profile)
    print(json.dumps(verdict.to_dict(), indent=2))
    return 0 if verdict.ok else 1


if __name__ == "__main__":
    sys.exit(main())
