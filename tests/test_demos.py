"""Tests for granite_demo.demos."""

import pytest

from granite_demo.demos import run_adapter, run_adapter_samples, run_decision_sample
from granite_demo.models import DecisionQuestion
from granite_demo.scenarios import ADAPTER_SAMPLES
from granite_demo.simulator import SimulatorBackend

B = SimulatorBackend()


def test_adapter_helpers_cover_every_sample_and_reject_unknown():
    results = run_adapter_samples(B)
    assert set(results) == set(ADAPTER_SAMPLES)
    assert all(c.simulated for c in results.values())
    with pytest.raises(ValueError):
        run_adapter(B, "nope", {})


def test_sample_outputs_match_their_intent():
    results = run_adapter_samples(B)
    assert results["guardian-core"].output["flagged"] is True
    assert results["answerability"].output["answerability"] == "unanswerable"
    assert results["hallucination_detection"].output["faithful"] is False
    assert results["citations"].output["citations"]


def test_decision_sample_ranks_payments_first_and_custom_question():
    assert run_decision_sample(B).output["choice"] == "payments"
    q = DecisionQuestion("q", "Which?", {"red": "color red", "blue": "color blue"})
    assert run_decision_sample(B, "I like blue", q).output["choice"] == "blue"
