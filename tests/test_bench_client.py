"""Tests for Docs/cuda-implementation/gs_cuda/bench_client.py (httpx.MockTransport stands in for the server)."""
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Docs" / "cuda-implementation"))

from gs_cuda import bench_client  # noqa: E402
from gs_cuda.bench_client import percentile, run, summarize  # noqa: E402

OK_BODY = {"answers": {"queue": {"choice": "payments", "probabilities": {"payments": 0.9}}}}


def client_with(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_percentile_nearest_rank():
    data = [10, 20, 30, 40, 50]
    assert percentile(data, 50) == 30
    assert percentile(data, 95) == 50
    assert percentile(data, 0) == 10


def test_percentile_rejects_bad_input():
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_summarize_reports_stats_and_rate():
    s = summarize([10.0, 20.0, 30.0], wall_seconds=1.5, errors=1)
    assert s["requests_ok"] == 3 and s["errors"] == 1
    assert s["mean_ms"] == 20.0 and s["p50_ms"] == 20.0 and s["max_ms"] == 30.0
    assert s["requests_per_second"] == 2.0


def test_summarize_with_no_successes():
    assert summarize([], 1.0, 4)["requests_ok"] == 0


def test_run_posts_documented_payload_and_counts_requests():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        assert request.url.path == "/v1/systemone"
        assert request.headers["Authorization"] == "Bearer k"
        return httpx.Response(200, json=OK_BODY)

    report = run("http://gpu-host/v1", "m", requests=3, warmup=2, api_key="k", client=client_with(handler))
    assert len(calls) == 5  # 2 warmup + 3 measured
    assert calls[0]["questions"]["queue"]["type"] == "choice" and calls[0]["model"] == "m"
    assert report["requests_ok"] == 3 and report["errors"] == 0 and report["measured"] is True


def test_run_counts_http_errors_without_aborting():
    state = {"n": 0}

    def handler(request):
        state["n"] += 1
        return httpx.Response(500) if state["n"] % 2 == 0 else httpx.Response(200, json=OK_BODY)

    report = run("http://h/v1", "m", requests=4, warmup=0, client=client_with(handler))
    assert report["errors"] == 2 and report["requests_ok"] == 2


def test_run_counts_unexpected_response_shape_as_error():
    report = run("http://h/v1", "m", requests=2, warmup=0, client=client_with(lambda r: httpx.Response(200, json={"oops": 1})))
    assert report["errors"] == 2 and report["requests_ok"] == 0


def test_run_fails_fast_when_warmup_fails():
    with pytest.raises(httpx.HTTPStatusError):
        run("http://h/v1", "m", requests=1, warmup=1, client=client_with(lambda r: httpx.Response(503)))


def test_run_validates_counts():
    with pytest.raises(ValueError):
        run("http://h/v1", "m", requests=0)


def test_main_requires_url_and_model(monkeypatch, capsys):
    monkeypatch.delenv("SWITCH_BASE_URL", raising=False)
    monkeypatch.delenv("SWITCH_MODEL", raising=False)
    assert bench_client.main([]) == 2
    assert "error:" in capsys.readouterr().err


def test_main_prints_report(monkeypatch, capsys):
    monkeypatch.setattr(bench_client, "run", lambda *a, **k: {"requests_ok": 5, "measured": True})
    assert bench_client.main(["--base-url", "http://h/v1", "--model", "m"]) == 0
    assert json.loads(capsys.readouterr().out)["requests_ok"] == 5


def test_main_exit_1_when_nothing_succeeded(monkeypatch):
    monkeypatch.setattr(bench_client, "run", lambda *a, **k: {"requests_ok": 0})
    assert bench_client.main(["--base-url", "http://h/v1", "--model", "m"]) == 1


def test_main_handles_connection_errors(monkeypatch, capsys):
    def boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(bench_client, "run", boom)
    assert bench_client.main(["--base-url", "http://h/v1", "--model", "m"]) == 2
    assert "error:" in capsys.readouterr().err
