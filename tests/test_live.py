"""Tests for granite_demo.live and granite_demo.factory using mocked HTTP and a fake Mellea (no GPU needed)."""

import json
import sys
import types

import httpx
import pytest

from granite_demo.backend import BackendError
from granite_demo.config import load_settings
from granite_demo.factory import make_backend
from granite_demo.live import LiveBackend
from granite_demo.models import DecisionQuestion
from granite_demo.simulator import SimulatorBackend

SETTINGS = load_settings({"MODE": "live", "SWITCH_BASE_URL": "http://gpu/v1", "SWITCH_MODEL": "ibm-granite/test", "SWITCH_API_KEY": "tok"})
Q = DecisionQuestion("queue", "Which team?", {"payments": "refunds", "account": None})

RESPONSE = {
    "answers": {"queue": {"type": "choice", "choice": "payments", "probabilities": {"payments": 0.9, "account": 0.1}, "confidence": 0.85}},
    "diagnostics": {"queue": {"label_mass": 0.93, "argmax_is_label": True}},
}


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_live_requires_url_and_model():
    with pytest.raises(BackendError):
        LiveBackend(load_settings({"MODE": "live"}))


def test_factory_selects_backend():
    assert isinstance(make_backend(load_settings({})), SimulatorBackend)
    assert isinstance(make_backend(SETTINGS), LiveBackend)


def test_decide_sends_systemone_request_and_parses_response():
    seen = {}

    def handler(request):
        seen.update(url=str(request.url), body=json.loads(request.content), auth=request.headers["authorization"])
        return httpx.Response(200, json=RESPONSE)

    call = LiveBackend(SETTINGS, client(handler)).decide("payout failed", Q)
    assert seen["url"] == "http://gpu/v1/systemone" and seen["auth"] == "Bearer tok"
    assert seen["body"]["model"] == "ibm-granite/test" and seen["body"]["state"] == "payout failed"
    assert seen["body"]["questions"]["queue"] == {"type": "choice", "instructions": "Which team?", "criteria": Q.options}
    assert call.simulated is False and call.output["choice"] == "payments" and call.output["label_mass"] == 0.93


def test_decide_http_and_shape_errors():
    with pytest.raises(BackendError, match="request failed"):
        LiveBackend(SETTINGS, client(lambda r: httpx.Response(501))).decide("x", Q)
    with pytest.raises(BackendError, match="Unexpected"):
        LiveBackend(SETTINGS, client(lambda r: httpx.Response(200, json={"answers": {}}))).decide("x", Q)


def test_check_health():
    ok = LiveBackend(SETTINGS, client(lambda r: httpx.Response(200, json={"data": []})))
    assert ok.check_health() == {"data": []}
    with pytest.raises(BackendError, match="not reachable"):
        LiveBackend(SETTINGS, client(lambda r: httpx.Response(503))).check_health()


@pytest.fixture
def fake_mellea(monkeypatch):
    """Install a minimal fake of the Mellea modules the live backend imports."""
    calls = {}

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    class Message:
        def __init__(self, role, content):
            self.role, self.content = role, content

    class Ctx:
        def __init__(self, msgs=()):
            self.msgs = list(msgs)

        def add(self, m):
            return Ctx(self.msgs + [m])

    class Document:
        def __init__(self, doc_id, text):
            self.doc_id, self.text = doc_id, text

    rag = types.SimpleNamespace(
        rewrite_question=lambda q, ctx, b: "Clean?",
        check_answerability=lambda q, d, ctx, b: "answerable",
        clarify_query=lambda q, d, ctx, b: "CLEAR",
        flag_hallucinated_content=lambda r, d, ctx, b: ["bad sentence"],
        find_citations=lambda a, d, ctx, b: [{"doc_id": "0", "span": "s"}],
    )

    def guardian_check(ctx, backend, criteria, target_role):
        calls["guardian"] = (criteria, target_role, ctx.msgs[0].content)
        return 0.8

    for name in ["mellea", "mellea.stdlib", "mellea.stdlib.components"]:
        mod(name)
    sys.modules["mellea.stdlib.components"].Document = Document
    intrinsic = mod("mellea.stdlib.components.intrinsic", rag=rag)
    intrinsic.__path__ = []
    mod("mellea.stdlib.components.chat", Message=Message)
    mod("mellea.stdlib.context", ChatContext=Ctx)
    mod("mellea.stdlib.components.intrinsic.guardian", guardian_check=guardian_check)
    return calls


def test_mellea_backed_adapters(fake_mellea):
    b = LiveBackend(SETTINGS, client(lambda r: httpx.Response(200)), mellea_backend=object())
    g = b.guardian("hi", "harm")
    assert g.output == {"criteria": "harm", "score": 0.8, "flagged": True} and fake_mellea["guardian"] == ("harm", "user", "hi")
    assert b.rewrite_query("q").output["rewritten"] == "Clean?"
    assert b.check_answerability("q", ["d"]).output["answerability"] == "answerable"
    assert b.clarify("q", ["d"]).output["clarification"] == "CLEAR"
    h = b.detect_hallucination("r", ["d"]).output
    assert h["flagged"] == ["bad sentence"] and h["faithful"] is False
    assert b.find_citations("a", ["d"]).output["citations"][0]["doc_id"] == "0"
    assert b.simulated is False


def test_missing_mellea_gives_clear_error(monkeypatch):
    for name in ["mellea", "mellea.backends", "mellea.backends.openai"]:
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(BackendError, match="Mellea is not installed"):
        LiveBackend(SETTINGS)._mellea_backend()
