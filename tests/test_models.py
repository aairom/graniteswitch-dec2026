"""Tests for granite_demo.models."""

from granite_demo.models import AdapterCall, DecisionQuestion, RoutingResult, timed


def test_adapter_call_control_token_and_dict():
    call = timed("citations", True, lambda: {"citations": []})
    assert isinstance(call, AdapterCall)
    assert call.control_token == "<|citations|>"
    assert call.to_dict()["simulated"] is True and call.latency_ms >= 0


def test_routing_result_decision_variants():
    assert RoutingResult(turn="t", blocked=True).decision == "blocked"
    assert RoutingResult(turn="t", quick_action="create_ticket").decision == "create_ticket"
    assert RoutingResult(turn="t", routes=["a", "b"]).decision == "a+b"
    assert RoutingResult(turn="t").total_latency_ms == 0


def test_routing_result_sums_step_latency_and_serialises():
    r = RoutingResult(turn="t", routes=["x"])
    r.steps.append(AdapterCall("decision", {}, 1.5, True))
    r.steps.append(AdapterCall("guardian-core", {}, 2.0, True))
    d = r.to_dict()
    assert d["total_latency_ms"] == 3.5 and d["decision"] == "x" and len(d["steps"]) == 2


def test_decision_question_holds_options():
    q = DecisionQuestion("q", "Which?", {"a": "first", "b": None})
    assert q.options["b"] is None
