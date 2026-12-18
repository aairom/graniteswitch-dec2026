"""Helpers shared by the CLI and the Streamlit app for Demo B (task-specific adapters)."""

from __future__ import annotations

from typing import Any, Optional

from .backend import SwitchBackend
from .models import AdapterCall, DecisionQuestion
from .scenarios import ADAPTER_SAMPLES, DECISION_SAMPLE


def run_adapter(backend: SwitchBackend, name: str, inputs: dict[str, Any]) -> AdapterCall:
    """Invoke the adapter function called ``name`` with ``inputs`` (keys as in ``ADAPTER_SAMPLES``)."""
    if name == "guardian-core":
        return backend.guardian(inputs["message"], inputs["criteria"])
    if name == "query_rewrite":
        return backend.rewrite_query(inputs["query"])
    if name == "answerability":
        return backend.check_answerability(inputs["question"], inputs["documents"])
    if name == "query_clarification":
        return backend.clarify(inputs["question"], inputs["documents"])
    if name == "hallucination_detection":
        return backend.detect_hallucination(inputs["response"], inputs["documents"])
    if name == "citations":
        return backend.find_citations(inputs["answer"], inputs["documents"])
    raise ValueError(f"Unknown adapter {name!r}; available: {list(ADAPTER_SAMPLES)}")


def run_adapter_samples(backend: SwitchBackend) -> dict[str, AdapterCall]:
    """Run every adapter once on its sample input."""
    return {name: run_adapter(backend, name, sample["inputs"]) for name, sample in ADAPTER_SAMPLES.items()}


def run_decision_sample(
    backend: SwitchBackend, state: Optional[str] = None, question: Optional[DecisionQuestion] = None
) -> AdapterCall:
    """Run the Decision adapter on the ticket-triage sample (or on a caller-supplied state/question)."""
    q = question or DecisionQuestion(DECISION_SAMPLE["id"], DECISION_SAMPLE["instructions"], DECISION_SAMPLE["options"])
    return backend.decide(state if state is not None else DECISION_SAMPLE["state"], q)
