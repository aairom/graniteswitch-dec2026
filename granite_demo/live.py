"""Live Granite Switch backend: a remote vLLM server, reached through Mellea and ``/v1/systemone``.

* Decision adapter  -> ``POST {SWITCH_BASE_URL}/systemone`` (vLLM 0.32 structured decisions, started with
  ``--logprobs-mode raw_logprobs``). Response shape: vLLM docs "Structured Decisions".
* All other adapters -> Mellea intrinsic wrappers (``guardian_check``, ``rag.*``), the recommended client
  from ``tutorials/guides/mellea_with_granite_switch.md`` in the Granite Switch repository.

Mellea is imported lazily so the simulator never needs it (``pip install -r requirements-live.txt``).
This backend cannot be exercised without a GPU server; the unit tests cover it with a mocked HTTP
transport and a fake Mellea backend.
"""

from __future__ import annotations

from typing import Any, Optional

import httpx

from .backend import BackendError, SwitchBackend
from .config import Settings
from .models import AdapterCall, DecisionQuestion, timed


class LiveBackend(SwitchBackend):
    name = "live"
    simulated = False

    def __init__(self, settings: Settings, client: Optional[httpx.Client] = None, mellea_backend: Any = None):
        if not settings.switch_base_url or not settings.switch_model:
            raise BackendError("MODE=live requires SWITCH_BASE_URL and SWITCH_MODEL in .env")
        self._s = settings
        self._client = client or httpx.Client(timeout=settings.request_timeout)
        self._mellea = mellea_backend

    # -- plumbing -----------------------------------------------------------------------
    def _mellea_backend(self) -> Any:
        """Create the Mellea OpenAIBackend on first use and register the embedded adapters."""
        if self._mellea is None:
            try:
                from mellea.backends.openai import OpenAIBackend
            except ImportError as exc:
                raise BackendError("Mellea is not installed: run `uv pip install -r requirements-live.txt`") from exc
            backend = OpenAIBackend(
                model_id=self._s.switch_model,
                base_url=self._s.switch_base_url,
                api_key=self._s.switch_api_key,
            )
            backend.register_embedded_adapter_model(self._s.switch_model)
            self._mellea = backend
        return self._mellea

    @staticmethod
    def _docs(documents: list[str]) -> list[Any]:
        from mellea.stdlib.components import Document

        return [Document(doc_id=str(i), text=t) for i, t in enumerate(documents)]

    @staticmethod
    def _chat(*messages: tuple[str, str]) -> Any:
        from mellea.stdlib.components.chat import Message
        from mellea.stdlib.context import ChatContext

        ctx = ChatContext()
        for role, content in messages:
            ctx = ctx.add(Message(role, content))
        return ctx

    def check_health(self) -> dict[str, Any]:
        """Ask the server which models it serves. Raises :class:`BackendError` when unreachable."""
        try:
            resp = self._client.get(f"{self._s.switch_base_url.rstrip('/')}/models")
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendError(f"Granite Switch server not reachable: {exc}") from exc
        return resp.json()

    # -- Decision adapter ---------------------------------------------------------------
    def decide(self, state: str, question: DecisionQuestion) -> AdapterCall:
        def run() -> dict:
            payload = {
                "model": self._s.switch_model,
                "state": state,
                "questions": {
                    question.id: {
                        "type": "choice",
                        "instructions": question.instructions,
                        "criteria": question.options,
                    }
                },
            }
            url = f"{self._s.switch_base_url.rstrip('/')}/systemone"
            try:
                resp = self._client.post(url, json=payload, headers={"Authorization": f"Bearer {self._s.switch_api_key}"})
                resp.raise_for_status()
                body = resp.json()
                answer = body["answers"][question.id]
            except httpx.HTTPError as exc:
                raise BackendError(f"/v1/systemone request failed: {exc}") from exc
            except (KeyError, ValueError) as exc:
                raise BackendError(f"Unexpected /v1/systemone response: {exc!r}") from exc
            diag = body.get("diagnostics", {}).get(question.id, {})
            return {
                "question_id": question.id,
                "choice": answer["choice"],
                "probabilities": answer["probabilities"],
                "confidence": answer.get("confidence"),
                "label_mass": diag.get("label_mass"),
            }

        return timed("decision", False, run)

    # -- guardian-core ------------------------------------------------------------------
    def guardian(self, message: str, criteria: str) -> AdapterCall:
        def run() -> dict:
            from mellea.stdlib.components.intrinsic.guardian import guardian_check

            score = float(guardian_check(self._chat(("user", message)), self._mellea_backend(), criteria, target_role="user"))
            return {"criteria": criteria, "score": round(score, 3), "flagged": score >= 0.5}

        return timed("guardian-core", False, run)

    # -- RAG adapters -------------------------------------------------------------------
    def rewrite_query(self, query: str) -> AdapterCall:
        def run() -> dict:
            from mellea.stdlib.components.intrinsic import rag
            from mellea.stdlib.context import ChatContext

            rewritten = rag.rewrite_question(query, ChatContext(), self._mellea_backend())
            return {"original": query, "rewritten": str(rewritten)}

        return timed("query_rewrite", False, run)

    def check_answerability(self, question: str, documents: list[str]) -> AdapterCall:
        def run() -> dict:
            from mellea.stdlib.components.intrinsic import rag
            from mellea.stdlib.context import ChatContext

            result = rag.check_answerability(question, self._docs(documents), ChatContext(), self._mellea_backend())
            return {"answerability": str(result)}

        return timed("answerability", False, run)

    def clarify(self, question: str, documents: list[str]) -> AdapterCall:
        def run() -> dict:
            from mellea.stdlib.components.intrinsic import rag
            from mellea.stdlib.context import ChatContext

            result = rag.clarify_query(question, self._docs(documents), ChatContext(), self._mellea_backend())
            return {"clarification": str(result)}

        return timed("query_clarification", False, run)

    def detect_hallucination(self, response: str, documents: list[str]) -> AdapterCall:
        def run() -> dict:
            from mellea.stdlib.components.intrinsic import rag

            # Mellea expects the context to end with a user turn; the response is passed separately.
            ctx = self._chat(("user", "Answer the question using the documents."))
            result = rag.flag_hallucinated_content(response, self._docs(documents), ctx, self._mellea_backend())
            flagged = list(result) if result else []
            return {"flagged": flagged, "faithful": not flagged}

        return timed("hallucination_detection", False, run)

    def find_citations(self, answer: str, documents: list[str]) -> AdapterCall:
        def run() -> dict:
            from mellea.stdlib.components.intrinsic import rag

            ctx = self._chat(("user", "Answer the question using the documents."))
            result = rag.find_citations(answer, self._docs(documents), ctx, self._mellea_backend())
            return {"citations": list(result) if result else []}

        return timed("citations", False, run)
