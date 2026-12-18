"""Demo C - a frontier model that "phones a friend": it calls Granite Switch tools during its agent loop.

Blog reference (cited, not measured here): on the MT-RAG-UN benchmark (507 multi-turn conversations),
Claude Opus 5.5 scored 36.8 overall alone and 48.8 with Granite Switch 8B (faithfulness 67.9 -> 84.8); it asked a
clarifying question in 67 of 78 ambiguous conversations versus 31 alone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .frontier import Frontier
from .tools import TOOL_SCHEMAS, ToolRunner

BLOG_REFERENCE = {
    "source": "IBM Research blog, Granite Switch 4.1.2 (17 Dec 2026); benchmark MT-RAG-UN, 507 conversations",
    "overall": {"frontier_alone": 36.8, "with_granite_switch_8b": 48.8},
    "answer_quality": {"frontier_alone": 69.3, "with_granite_switch_8b": 76.8},
    "faithfulness": {"frontier_alone": 67.9, "with_granite_switch_8b": 84.8},
    "clarifying_questions_in_78_ambiguous": {"frontier_alone": 31, "with_granite_switch_8b": 67},
}

SYSTEM_PROMPT = (
    "You are a careful assistant answering from the passages provided. Before answering, use the Granite Switch "
    "tools: clarify_query for ambiguous questions, check_answerability, detect_hallucination on your draft, and "
    "generate_citations for the final answer. If a tool says to clarify or that the question is unanswerable, say so."
)


@dataclass
class AgentTrace:
    """Everything that happened in one agent run, for display and for the output file."""

    scenario: str
    frontier: str
    simulated: bool
    events: list[dict[str, Any]] = field(default_factory=list)
    final_answer: str = ""
    tool_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "frontier": self.frontier,
            "simulated": self.simulated,
            "tool_calls": self.tool_calls,
            "final_answer": self.final_answer,
            "events": self.events,
        }


def _context(scenario: dict[str, Any]) -> str:
    passages = "\n".join(f"[doc {i}] {d}" for i, d in enumerate(scenario["documents"]))
    return f"Passages:\n{passages}\n\nQuestion: {scenario['question']}"


def run_agent(
    frontier: Frontier, runner: ToolRunner, scenario: dict[str, Any], name: str = "", max_steps: int = 8
) -> AgentTrace:
    """Let ``frontier`` call Granite Switch tools until it answers (at most ``max_steps`` model turns)."""
    trace = AgentTrace(scenario=name or scenario["question"], frontier=frontier.name, simulated=frontier.simulated or runner.backend.simulated)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _context(scenario)},
    ]
    for _ in range(max_steps):
        reply = frontier.chat(messages, TOOL_SCHEMAS)
        messages.append(reply)
        calls = reply.get("tool_calls") or []
        if not calls:
            trace.final_answer = reply.get("content") or ""
            trace.events.append({"kind": "final", "content": trace.final_answer})
            return trace
        for call in calls:
            fn = call["function"]
            try:
                args = json.loads(fn["arguments"]) if fn.get("arguments") else {}
                outcome = runner.call(fn["name"], args)
                payload = json.dumps(outcome)
            except Exception as exc:  # report tool failures back to the model instead of crashing the loop
                args = {}
                outcome = {"error": str(exc)}
                payload = json.dumps({"result": {}, **outcome})
            trace.tool_calls += 1
            trace.events.append({"kind": "tool", "name": fn["name"], "arguments": args, "outcome": outcome})
            messages.append({"role": "tool", "tool_call_id": call["id"], "name": fn["name"], "content": payload})
    trace.final_answer = "(stopped: step limit reached before the model answered)"
    trace.events.append({"kind": "final", "content": trace.final_answer})
    return trace


def run_alone(frontier: Frontier, scenario: dict[str, Any], name: str = "") -> AgentTrace:
    """Baseline: the same frontier model answers with no Granite Switch tools."""
    trace = AgentTrace(scenario=name or scenario["question"], frontier=frontier.name, simulated=frontier.simulated)
    reply = frontier.chat(
        [{"role": "system", "content": "Answer from the passages provided."}, {"role": "user", "content": _context(scenario)}],
        None,
    )
    trace.final_answer = reply.get("content") or ""
    trace.events.append({"kind": "final", "content": trace.final_answer})
    return trace
