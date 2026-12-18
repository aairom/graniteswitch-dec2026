"""Shared data types used by every backend and demo."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class AdapterCall:
    """Result of one adapter-function invocation on a Granite Switch model.

    In Granite Switch each adapter function is activated by a control token placed in the
    input sequence (``<|name|>``); ``control_token`` shows which one handled the call.
    ``latency_ms`` is wall-clock time measured around the call; for the simulator it only
    times local Python code and must not be read as model latency.
    """

    adapter: str
    output: dict[str, Any]
    latency_ms: float
    simulated: bool

    @property
    def control_token(self) -> str:
        return f"<|{self.adapter}|>"

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter,
            "control_token": self.control_token,
            "output": self.output,
            "latency_ms": round(self.latency_ms, 2),
            "simulated": self.simulated,
        }


def timed(adapter: str, simulated: bool, fn: Callable[[], dict[str, Any]]) -> AdapterCall:
    """Run ``fn`` and wrap its output in an :class:`AdapterCall` with measured latency."""
    start = time.perf_counter()
    output = fn()
    return AdapterCall(adapter, output, (time.perf_counter() - start) * 1000.0, simulated)


@dataclass
class DecisionQuestion:
    """A labelled question for the Decision adapter (``choice`` type).

    ``options`` maps an option name to an optional description, mirroring the
    ``criteria`` field of vLLM's ``/v1/systemone`` endpoint.
    """

    id: str
    instructions: str
    options: dict[str, Optional[str]]


@dataclass
class RoutingResult:
    """Outcome of routing one user turn (guardian -> quick action -> router)."""

    turn: str
    steps: list[AdapterCall] = field(default_factory=list)
    blocked: bool = False
    quick_action: Optional[str] = None
    routes: list[str] = field(default_factory=list)

    @property
    def total_latency_ms(self) -> float:
        return sum(s.latency_ms for s in self.steps)

    @property
    def decision(self) -> str:
        """One-word summary: blocked, quick action name, or the chosen route(s)."""
        if self.blocked:
            return "blocked"
        if self.quick_action:
            return self.quick_action
        return "+".join(self.routes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "decision": self.decision,
            "blocked": self.blocked,
            "quick_action": self.quick_action,
            "routes": self.routes,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "steps": [s.to_dict() for s in self.steps],
        }
