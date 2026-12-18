"""Latency benchmark for a running Granite Switch server (``/v1/systemone`` or chat completions).

Every number it prints is MEASURED against the server you point it at; nothing is quoted from papers or blogs.
Pure helpers (``percentile``, ``summarize``) are unit-tested; ``run`` takes an injectable ``httpx.Client``
so tests can use ``httpx.MockTransport`` instead of a GPU server.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from typing import Optional

import httpx

SAMPLE_QUESTION = {
    "instructions": "Which team should handle this ticket?",
    "criteria": {"payments": "Money movement problems", "account": "Login or profile problems", "other": "Anything else"},
}
SAMPLE_STATE = "My payouts have failed three times, please refund me."


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (``pct`` in 0..100) of a non-empty list."""
    if not values:
        raise ValueError("percentile of an empty list")
    if not 0 <= pct <= 100:
        raise ValueError("pct must be between 0 and 100")
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize(latencies_ms: list[float], wall_seconds: float, errors: int) -> dict:
    """Aggregate per-request latencies into the report dictionary."""
    if not latencies_ms:
        return {"requests_ok": 0, "errors": errors, "note": "no successful request"}
    return {
        "requests_ok": len(latencies_ms),
        "errors": errors,
        "mean_ms": round(statistics.fmean(latencies_ms), 2),
        "p50_ms": round(percentile(latencies_ms, 50), 2),
        "p95_ms": round(percentile(latencies_ms, 95), 2),
        "max_ms": round(max(latencies_ms), 2),
        "requests_per_second": round(len(latencies_ms) / wall_seconds, 2) if wall_seconds > 0 else None,
    }


def run(
    base_url: str,
    model: str,
    requests: int = 20,
    warmup: int = 2,
    api_key: str = "unused",
    client: Optional[httpx.Client] = None,
) -> dict:
    """Send ``warmup`` + ``requests`` Decision-adapter calls sequentially and report latency statistics."""
    if requests < 1 or warmup < 0:
        raise ValueError("requests must be >= 1 and warmup >= 0")
    own = client is None
    client = client or httpx.Client(timeout=60.0)
    url = f"{base_url.rstrip('/')}/systemone"
    payload = {"model": model, "state": SAMPLE_STATE, "questions": {"queue": {"type": "choice", **SAMPLE_QUESTION}}}
    headers = {"Authorization": f"Bearer {api_key}"}

    def one() -> float:
        t0 = time.perf_counter()
        resp = client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        resp.json()["answers"]["queue"]  # fail loudly if the response shape is not the documented one
        return (time.perf_counter() - t0) * 1000.0

    try:
        for _ in range(warmup):
            one()
        latencies, errors = [], 0
        start = time.perf_counter()
        for _ in range(requests):
            try:
                latencies.append(one())
            except (httpx.HTTPError, KeyError, ValueError):
                errors += 1
        wall = time.perf_counter() - start
    finally:
        if own:
            client.close()

    report = summarize(latencies, wall, errors)
    report.update({"endpoint": "/v1/systemone", "model": model, "warmup": warmup, "measured": True})
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Measure /v1/systemone latency on a Granite Switch server")
    parser.add_argument("--base-url", default=os.environ.get("SWITCH_BASE_URL", ""), help="e.g. the value of SWITCH_BASE_URL in .env")
    parser.add_argument("--model", default=os.environ.get("SWITCH_MODEL", ""))
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args(argv)
    if not args.base_url or not args.model:
        print("error: set --base-url/--model or SWITCH_BASE_URL/SWITCH_MODEL", file=sys.stderr)
        return 2
    try:
        report = run(args.base_url, args.model, args.requests, args.warmup, os.environ.get("SWITCH_API_KEY", "unused"))
    except (httpx.HTTPError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report.get("requests_ok") else 1


if __name__ == "__main__":
    sys.exit(main())
