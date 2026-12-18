"""MCP server exposing the four Granite Switch agent functions as tools (stdio transport).

Mirrors the blog's pattern: "when exposed as an MCP server, any model (not just Granite) can use its own
native tool-calling capabilities to ask Granite Switch to run these functions on its behalf". The blog's own
server is an IBM-internal repository and is not reproduced; this one wraps the demo's shared ``ToolRunner``,
so the simulator or a live Granite Switch server (``MODE`` in ``.env``) answers the calls.

Run:  .venv/bin/python mcp_server.py
Documents to ground on are passed per call (``documents``) or read from ``input/*.txt`` and ``input/*.md``.
Written for the ``mcp`` 2.x SDK (``MCPServer``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Optional

from mcp.server.mcpserver import MCPServer

from granite_demo.config import load_settings
from granite_demo.factory import make_backend
from granite_demo.io_utils import read_input_documents
from granite_demo.tools import ToolRunner

INSTRUCTIONS = (
    "Granite Switch agent functions: clarify_query, check_answerability, detect_hallucination, generate_citations. "
    "Pass the passages to ground on in `documents`, or leave it empty to use the files in the project's input/ folder."
)

Documents = Annotated[Optional[list[str]], "Passages to ground on; defaults to input/ files"]


def build_server(runner: ToolRunner) -> MCPServer:
    """Create the MCP server; every tool delegates to ``runner`` (no duplicated logic)."""
    server = MCPServer("granite-switch-demo", instructions=INSTRUCTIONS)

    @server.tool(description="Granite Switch query_clarification: returns CLEAR or a follow-up question for the user.")
    def clarify_query(question: str, documents: Documents = None) -> dict[str, Any]:
        return runner.call("clarify_query", {"question": question, "documents": documents})

    @server.tool(description="Granite Switch answerability: are the passages able to answer the question?")
    def check_answerability(question: str, documents: Documents = None) -> dict[str, Any]:
        return runner.call("check_answerability", {"question": question, "documents": documents})

    @server.tool(description="Granite Switch hallucination_detection: sentences of a draft that the passages do not support.")
    def detect_hallucination(response: str, documents: Documents = None) -> dict[str, Any]:
        return runner.call("detect_hallucination", {"response": response, "documents": documents})

    @server.tool(description="Granite Switch citations: passage spans that support an answer.")
    def generate_citations(answer: str, documents: Documents = None) -> dict[str, Any]:
        return runner.call("generate_citations", {"answer": answer, "documents": documents})

    return server


def main() -> None:
    settings = load_settings()
    backend = make_backend(settings)
    input_dir = Path(__file__).resolve().parent / "input"
    server = build_server(ToolRunner(backend, read_input_documents(input_dir)))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
