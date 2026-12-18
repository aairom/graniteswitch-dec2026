"""Frontier-model clients for the "phone a friend" demo.

* :class:`ScriptedFrontier` - an offline stand-in that follows a fixed policy (clarify -> answerable? ->
  check draft -> cite). It is NOT a language model; it exists so the tool-calling flow is runnable
  without any endpoint. Anything it produces is SIMULATED.
* :class:`OpenAIFrontier` - any OpenAI-compatible ``/chat/completions`` endpoint with tool calling
  (a hosted frontier model, or a local llama.cpp / Ollama server), configured through ``.env``.
"""

from __future__ import annotations

import json
from typing import Any, Optional, Protocol

import httpx

from .backend import BackendError
from .config import Settings
from .text import sentences


class Frontier(Protocol):
    name: str
    simulated: bool

    def chat(self, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]]) -> dict[str, Any]:
        """Return the next assistant message (OpenAI message dict, possibly with ``tool_calls``)."""


def _call(n: int, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"id": f"call_{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class ScriptedFrontier:
    name = "scripted-frontier"
    simulated = True

    def __init__(self, scenario: dict[str, Any]):
        self._q = scenario["question"]
        self._draft = scenario.get("draft") or scenario["alone_answer"]
        self._alone = scenario["alone_answer"]

    def chat(self, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]]) -> dict[str, Any]:
        if not tools:  # frontier model on its own: answers straight away
            return {"role": "assistant", "content": self._alone}

        results = {m["name"]: json.loads(m["content"])["result"] for m in messages if m.get("role") == "tool"}
        n = len(results) + 1

        def ask(name: str, **args: Any) -> dict[str, Any]:
            return {"role": "assistant", "content": None, "tool_calls": [_call(n, name, args)]}

        if "clarify_query" not in results:
            return ask("clarify_query", question=self._q)
        clarification = results["clarify_query"]["clarification"]
        if clarification != "CLEAR":
            return {"role": "assistant", "content": f"Before I answer, a clarifying question: {clarification}"}

        if "check_answerability" not in results:
            return ask("check_answerability", question=self._q)
        if results["check_answerability"]["answerability"] != "answerable":
            return {"role": "assistant", "content": "I can't answer that from the provided documents."}

        if "detect_hallucination" not in results:
            return ask("detect_hallucination", response=self._draft)
        unsupported = {f["sentence"] for f in results["detect_hallucination"]["flagged"]}
        grounded = " ".join(s for s in sentences(self._draft) if s not in unsupported)

        if "generate_citations" not in results:
            return ask("generate_citations", answer=grounded)
        spans = results["generate_citations"]["citations"]
        refs = ", ".join(f"[doc {c['doc_id']}]" for c in spans)
        removed = f" (removed {len(unsupported)} unsupported sentence(s))" if unsupported else ""
        return {"role": "assistant", "content": f"{grounded} {refs}{removed}".strip()}


class OpenAIFrontier:
    simulated = False

    def __init__(self, settings: Settings, client: Optional[httpx.Client] = None):
        if not settings.frontier_base_url or not settings.frontier_model:
            raise BackendError("FRONTIER_MODE=openai requires FRONTIER_BASE_URL and FRONTIER_MODEL in .env")
        self._s = settings
        self._client = client or httpx.Client(timeout=settings.request_timeout)
        self.name = settings.frontier_model

    def chat(self, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]]) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self._s.frontier_model, "messages": messages}
        if tools:
            payload["tools"] = tools
        headers = {"Authorization": f"Bearer {self._s.frontier_api_key}"} if self._s.frontier_api_key else {}
        try:
            resp = self._client.post(f"{self._s.frontier_base_url.rstrip('/')}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]
        except httpx.HTTPError as exc:
            raise BackendError(f"Frontier model request failed: {exc}") from exc
        except (KeyError, IndexError, ValueError) as exc:
            raise BackendError(f"Unexpected frontier response: {exc!r}") from exc


def make_frontier(settings: Settings, scenario: dict[str, Any]) -> Frontier:
    """Return the frontier client selected by ``FRONTIER_MODE``."""
    if settings.frontier_mode == "openai":
        return OpenAIFrontier(settings)
    return ScriptedFrontier(scenario)
