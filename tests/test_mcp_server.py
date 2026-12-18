"""Tests for mcp_server (in-process: tools are listed and called without a stdio transport)."""

import asyncio

import mcp_server
from granite_demo.scenarios import AGENT_SCENARIOS
from granite_demo.simulator import SimulatorBackend
from granite_demo.tools import TOOL_NAMES, ToolRunner

DOCS = AGENT_SCENARIOS["hallucinated"]["documents"]


def _server():
    return mcp_server.build_server(ToolRunner(SimulatorBackend(), DOCS))


def test_server_lists_the_four_tools():
    names = [t.name for t in asyncio.run(_server().list_tools())]
    assert names == TOOL_NAMES


def test_each_tool_is_callable_and_returns_structured_result():
    server = _server()
    calls = {
        "clarify_query": {"question": "Tell me about it"},
        "check_answerability": {"question": "How many chambers does the heart have?"},
        "detect_hallucination": {"response": "The heart has four chambers. It runs on helium."},
        "generate_citations": {"answer": "The heart has four chambers."},
    }

    async def go():
        return {name: await server.call_tool(name, args) for name, args in calls.items()}

    results = asyncio.run(go())
    for name, res in results.items():
        assert not res.is_error, name
        assert res.structured_content["simulated"] is True
    assert len(results["detect_hallucination"].structured_content["result"]["flagged"]) == 1
    assert results["generate_citations"].structured_content["result"]["citations"]


def test_explicit_documents_override_default_documents():
    server = _server()
    res = asyncio.run(
        server.call_tool("check_answerability", {"question": "How many moons?", "documents": ["Mars has two moons."]})
    )
    assert res.structured_content["result"]["answerability"] == "answerable"
