"""The four Granite Switch agent functions exposed as tools (OpenAI tool-calling format).

The blog's "phone a friend" pattern: a frontier model uses its own native tool calling to ask
Granite Switch for query clarification, an answerability check, hallucination detection and
citation generation. The same schemas and dispatcher back both the in-process agent loop
(``agent.py``) and the MCP server (``mcp_server.py``), so there is one implementation.
"""

from __future__ import annotations

from typing import Any, Optional

from .backend import SwitchBackend

_DOCS_PROP = {
    "type": "array",
    "items": {"type": "string"},
    "description": "Optional passages to ground on. Defaults to the passages retrieved for this session.",
}


def _tool(name: str, description: str, arg: str, arg_desc: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {arg: {"type": "string", "description": arg_desc}, "documents": _DOCS_PROP},
                "required": [arg],
            },
        },
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    _tool(
        "clarify_query",
        "Ask Granite Switch whether the user's question is ambiguous. Returns CLEAR or a follow-up question to ask the user.",
        "question",
        "The user's question",
    ),
    _tool(
        "check_answerability",
        "Ask Granite Switch whether the retrieved passages can answer the question. Returns answerable or unanswerable.",
        "question",
        "The user's question",
    ),
    _tool(
        "detect_hallucination",
        "Ask Granite Switch which sentences of a draft answer are not supported by the retrieved passages.",
        "response",
        "The draft answer to check",
    ),
    _tool(
        "generate_citations",
        "Ask Granite Switch for the passage spans that support an answer.",
        "answer",
        "The answer to find supporting spans for",
    ),
]

TOOL_NAMES = [t["function"]["name"] for t in TOOL_SCHEMAS]


class ToolError(ValueError):
    """Raised for an unknown tool name or missing/invalid arguments."""


class ToolRunner:
    """Dispatch tool calls to a :class:`SwitchBackend`."""

    def __init__(self, backend: SwitchBackend, documents: Optional[list[str]] = None):
        self.backend = backend
        self.documents = list(documents or [])

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run tool ``name``; return ``{adapter, control_token, simulated, latency_ms, result}``."""
        if name not in TOOL_NAMES:
            raise ToolError(f"Unknown tool {name!r}; available: {TOOL_NAMES}")
        docs = arguments.get("documents") or self.documents

        def need(key: str) -> str:
            value = arguments.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ToolError(f"Tool {name!r} requires a non-empty string argument {key!r}")
            return value

        if name == "clarify_query":
            call = self.backend.clarify(need("question"), docs)
        elif name == "check_answerability":
            call = self.backend.check_answerability(need("question"), docs)
        elif name == "detect_hallucination":
            call = self.backend.detect_hallucination(need("response"), docs)
        else:
            call = self.backend.find_citations(need("answer"), docs)
        return {
            "adapter": call.adapter,
            "control_token": call.control_token,
            "simulated": call.simulated,
            "latency_ms": round(call.latency_ms, 2),
            "result": call.output,
        }
