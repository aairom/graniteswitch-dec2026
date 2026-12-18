"""Tests for granite_demo.scenarios (data sanity)."""

from granite_demo.scenarios import ADAPTER_SAMPLES, AGENT_SCENARIOS, DECISION_SAMPLE, ROUTING_TURNS


def test_routing_turns_have_text_and_expected_label():
    assert len(ROUTING_TURNS) >= 10
    assert all(t["turn"] and t["expected"] for t in ROUTING_TURNS)


def test_adapter_samples_cover_the_six_adapters():
    assert set(ADAPTER_SAMPLES) == {
        "guardian-core", "query_rewrite", "answerability", "query_clarification", "hallucination_detection", "citations",
    }
    assert all(s["description"] and s["inputs"] for s in ADAPTER_SAMPLES.values())


def test_decision_sample_and_agent_scenarios_are_complete():
    assert len(DECISION_SAMPLE["options"]) >= 2
    for sc in AGENT_SCENARIOS.values():
        assert sc["question"] and sc["documents"] and sc["alone_answer"] and sc["label"]
