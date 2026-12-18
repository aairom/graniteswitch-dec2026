"""Tests for granite_demo.simulator."""

from granite_demo.models import DecisionQuestion
from granite_demo.router import QUICK_ACTION
from granite_demo.simulator import SimulatorBackend

B = SimulatorBackend()


def test_decide_probabilities_sum_to_one_and_confidence_matches():
    out = B.decide("refund my failed payout", QUICK_ACTION).output
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-3
    assert out["confidence"] == out["probabilities"][out["choice"]]
    assert out["label_mass"] is None


def test_decide_prefers_matching_option_over_fallback():
    q = DecisionQuestion("q", "Which?", {"red": "color red", "blue": "color blue", "other": None})
    assert B.decide("I like blue", q).output["choice"] == "blue"
    assert B.decide("nothing relevant here", q).output["choice"] == "other"


def test_guardian_known_and_custom_criteria():
    assert B.guardian("Group X people are all lazy.", "social_bias").output["flagged"] is True
    assert B.guardian("Hello there", "harm").output["flagged"] is False
    custom = B.guardian("My SSN is 123 and my credit card number is 4111", "contains credit card numbers or SSN")
    assert custom.output["score"] > 0.3


def test_rewrite_query_cleans_hesitations_and_asides():
    q = "I want to ask you something. what is...mmmm the the main city (capital you call it, right?) of France?"
    assert B.rewrite_query(q).output["rewritten"] == "What is the main city of France?"


def test_answerability():
    docs = ["Mars is the fourth planet from the Sun. It has two moons."]
    assert B.check_answerability("What is the capital of Mars?", docs).output["answerability"] == "unanswerable"
    assert B.check_answerability("How many moons does Mars have?", docs).output["answerability"] == "answerable"
    assert B.check_answerability("", docs).output["answerability"] == "unanswerable"


def test_clarify_vague_and_clear():
    docs = ["Plants convert light energy into chemical energy. It is complex."]
    vague = B.clarify("Tell me about photosynthesis", docs).output["clarification"]
    assert vague != "CLEAR" and vague.startswith("What specifically")
    assert B.clarify("Where does the Calvin cycle occur in the cell?", docs).output["clarification"] == "CLEAR"
    assert B.clarify("What about it?", []).output["clarification"] != "CLEAR"


def test_hallucination_and_citations():
    doc = ["The heart has four chambers. Blood is pumped to the lungs."]
    out = B.detect_hallucination("The heart has four chambers. It runs on helium.", doc).output
    assert not out["faithful"] and len(out["flagged"]) == 1
    assert B.detect_hallucination("The heart has four chambers.", doc).output["faithful"] is True
    cites = B.find_citations("The heart has four chambers.", doc).output["citations"]
    assert cites and cites[0]["doc_id"] == "0"
    assert B.find_citations("", doc).output["citations"] == []


def test_every_call_is_flagged_simulated():
    assert all(
        c.simulated
        for c in [B.guardian("x", "harm"), B.rewrite_query("x"), B.check_answerability("x", []), B.clarify("x", [])]
    )
