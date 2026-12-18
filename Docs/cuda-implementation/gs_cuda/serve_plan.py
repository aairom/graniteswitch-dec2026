"""Build the ``vllm`` command that serves a Granite Switch checkpoint on CUDA.

Only flags documented by the Granite Switch repository or by vLLM are used:

* ``--dtype bfloat16`` and a capped ``--max-model-len`` (docs/SUPPORTED_MODELS.md explains why both matter:
  composed configs carry ``torch_dtype: null`` and a huge ``max_position_embeddings``),
* ``--logprobs-mode raw_logprobs`` (needed for the Decision adapter's ``/v1/systemone`` probabilities),
* ``--tensor-parallel-size`` for multi-GPU profiles.

The plan is built, not executed, here: ``cuda-serve.sh`` prints it (default) or runs it (``--run``).
"""

from __future__ import annotations

import argparse
import shlex
import sys
from typing import Optional

from .preflight import load_profiles

FORBIDDEN_PORTS = {5000}  # reserved by AirDrop on macOS; never serve there


def build_command(
    profile: str,
    model: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    profiles: Optional[dict] = None,
) -> list[str]:
    """Return the argv list that starts the vLLM OpenAI-compatible server for ``profile``."""
    profiles = profiles if profiles is not None else load_profiles()
    if profile not in profiles:
        raise KeyError(f"unknown profile {profile!r}; choose from {sorted(profiles)}")
    spec = profiles[profile]
    checkpoint = model or spec.get("default_checkpoint")
    if not checkpoint:
        raise ValueError(f"profile {profile} has no default checkpoint: pass --model <composed checkpoint path or repo id>")
    if not 1 <= port <= 65535 or port in FORBIDDEN_PORTS:
        raise ValueError(f"invalid or reserved port {port}")

    cmd = [
        "python",  # the serving host's interpreter, resolved from PATH
        "-m", "vllm.entrypoints.openai.api_server",
        "--model", checkpoint,
        "--host", host,
        "--port", str(port),
        "--dtype", "bfloat16",
        "--max-model-len", str(spec["max_model_len"]),
        "--gpu-memory-utilization", str(spec["gpu_memory_utilization"]),
        "--logprobs-mode", "raw_logprobs",
    ]
    if spec["tensor_parallel"] > 1:
        cmd += ["--tensor-parallel-size", str(spec["tensor_parallel"])]
    return cmd


def render(cmd: list[str]) -> str:
    """Shell-quoted form, one ``--flag value`` pair per line, for display and copy-paste."""
    lines: list[str] = []
    for part in (shlex.quote(c) for c in cmd):
        if part.startswith("--") or not lines:
            lines.append(part)
        else:
            lines[-1] += " " + part
    return " \\\n  ".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Print (or run) the vLLM command for a Granite Switch profile")
    parser.add_argument("--profile", default="8b-single-gpu")
    parser.add_argument("--model", help="composed checkpoint path or HF repo id (required for profiles without a default)")
    parser.add_argument("--host", default="127.0.0.1", help="bind address; use 0.0.0.0 only behind a firewall or proxy")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--run", action="store_true", help="execute the command instead of printing it")
    args = parser.parse_args(argv)

    try:
        cmd = build_command(args.profile, args.model, args.host, args.port)
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not args.run:
        print(render(cmd))
        return 0

    import os

    os.execvp(cmd[0], cmd)  # replaces this process; vLLM then owns signals and logs
    return 0  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
