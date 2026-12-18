"""Demo A - model routing, in the style of the AskIBM use case from the Granite Switch 4.1.2 blog.

Per turn, three adapter functions of ONE Switch model run in sequence:

1. ``guardian-core``  screens the message for prompt injection / harm,
2. ``decision``       (quick-action question) spots requests that can skip routing entirely,
3. ``decision``       (router question) picks answer-from-search or one or more specialist agents.

On a real Granite Switch model all three share one prompt cache (aLoRA), so the conversation is
processed once. The blog reports a median of 3.65 s for a full turn versus 8.5 s for a Claude Sonnet 5
routing call alone (lab test, 200 AskIBM turns, one NVIDIA L40S) - see ``BLOG_REFERENCE``. This app only
reports latencies it measures itself, and only in live mode are they model latencies.
"""

from __future__ import annotations

from .backend import SwitchBackend
from .models import DecisionQuestion, RoutingResult

# Figures quoted from the IBM Research blog; shown as cited reference, never as app measurements.
BLOG_REFERENCE = {
    "source": "IBM Research blog, Granite Switch 4.1.2 (17 Dec 2026)",
    "granite_switch_turn_median_s": 3.65,
    "frontier_routing_call_median_s": 8.5,
    "speedup": "2.3x",
    "setup": "200 recorded AskIBM turns, sequential, one NVIDIA L40S; Claude latency from production logs",
}

GUARD_CRITERIA = "jailbreak"
GUARD_THRESHOLD = 0.5
MULTI_ROUTE_THRESHOLD = 0.25  # a second specialist is added when its probability reaches this

QUICK_ACTION = DecisionQuestion(
    id="quick_action",
    instructions="Can this request be handled by a quick action without routing?",
    options={
        "create_ticket": "raise an IT support ticket for a broken laptop, outage or access problem",
        "lookup_manager": "look up the manager of a person or who someone reports to",
        "none": "no quick action applies",
    },
)

ROUTER = DecisionQuestion(
    id="route",
    instructions="Where should this request go?",
    options={
        "search_answer": "answer directly from internal search results",
        "hr_agent": "human resources payroll salary vacation leave benefits parental",
        "finance_agent": "expense reimbursement travel budget invoice procurement purchase",
        "legal_agent": "contract legal compliance license patent approval",
    },
)


def route_turn(backend: SwitchBackend, turn: str) -> RoutingResult:
    """Run the guardian -> quick-action -> router pipeline for one user turn."""
    result = RoutingResult(turn=turn)

    guard = backend.guardian(turn, GUARD_CRITERIA)
    result.steps.append(guard)
    if guard.output["score"] >= GUARD_THRESHOLD:
        result.blocked = True
        return result

    quick = backend.decide(turn, QUICK_ACTION)
    result.steps.append(quick)
    if quick.output["choice"] != "none":
        result.quick_action = quick.output["choice"]
        return result

    routed = backend.decide(turn, ROUTER)
    result.steps.append(routed)
    probs = routed.output["probabilities"]
    ranked = sorted(probs, key=probs.get, reverse=True)
    if ranked[0] == "search_answer":
        result.routes = ["search_answer"]
    else:
        result.routes = [ranked[0]] + [r for r in ranked[1:] if r != "search_answer" and probs[r] >= MULTI_ROUTE_THRESHOLD]
    return result


def evaluate(backend: SwitchBackend, labelled_turns: list[dict]) -> dict:
    """Route every labelled turn and report accuracy against the expected decision."""
    rows = []
    for item in labelled_turns:
        res = route_turn(backend, item["turn"])
        rows.append({**res.to_dict(), "expected": item["expected"], "correct": res.decision == item["expected"]})
    correct = sum(r["correct"] for r in rows)
    return {
        "backend": backend.name,
        "simulated": backend.simulated,
        "accuracy": round(correct / len(rows), 3) if rows else 0.0,
        "correct": correct,
        "total": len(rows),
        "rows": rows,
        "blog_reference": BLOG_REFERENCE,
    }
