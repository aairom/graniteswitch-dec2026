"""The contract every Granite Switch backend (simulator or live) implements.

One Granite Switch checkpoint embeds many adapter functions. Every method below maps to one
of them and returns an :class:`AdapterCall`, so the demos never care which backend is active.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .models import AdapterCall, DecisionQuestion


class BackendError(RuntimeError):
    """Raised when a live Granite Switch server cannot be reached or answers unexpectedly."""


class SwitchBackend(ABC):
    name: str = "abstract"
    simulated: bool = True

    @abstractmethod
    def decide(self, state: str, question: DecisionQuestion) -> AdapterCall:
        """Decision adapter: calibrated probability per option.

        Output keys: ``choice``, ``probabilities``, ``confidence``, ``label_mass`` (None when simulated).
        """

    @abstractmethod
    def guardian(self, message: str, criteria: str) -> AdapterCall:
        """guardian-core adapter. Output keys: ``criteria``, ``score`` (0 safe .. 1 harmful), ``flagged``."""

    @abstractmethod
    def rewrite_query(self, query: str) -> AdapterCall:
        """query_rewrite adapter. Output key: ``rewritten``."""

    @abstractmethod
    def check_answerability(self, question: str, documents: list[str]) -> AdapterCall:
        """answerability adapter. Output key: ``answerability`` ("answerable" | "unanswerable")."""

    @abstractmethod
    def clarify(self, question: str, documents: list[str]) -> AdapterCall:
        """query_clarification adapter. Output key: ``clarification`` ("CLEAR" or a follow-up question)."""

    @abstractmethod
    def detect_hallucination(self, response: str, documents: list[str]) -> AdapterCall:
        """hallucination_detection adapter. Output key: ``flagged`` (list of unsupported sentences)."""

    @abstractmethod
    def find_citations(self, answer: str, documents: list[str]) -> AdapterCall:
        """citations adapter. Output key: ``citations`` (list of dicts with ``doc_id`` and ``span``)."""
