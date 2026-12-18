"""Tests for granite_demo.tools."""

import pytest

from granite_demo.simulator import SimulatorBackend
from granite_demo.tools import TOOL_NAMES, TOOL_SCHEMAS, ToolError, ToolRunner

B = SimulatorBackend()


def test_schemas_match_tool_names_and_require_one_argument():
    assert TOOL_NAMES == ["clarify_query", "check_answerability", "detect_hallucination", "generate_citations"]
    for t in TOOL_SCHEMAS:
        assert t["type"] == "function" and len(t["function"]["parameters"]["required"]) == 1


def test_tool_runner_dispatch_defaults_documents_and_errors():
    runner = ToolRunner(B, ["Mars has two moons."])
    out = runner.call("check_answerability", {"question": "How many moons does Mars have?"})
    assert out["adapter"] == "answerability" and out["control_token"] == "<|answerability|>" and out["simulated"]
    assert out["result"]["answerability"] == "answerable"
    override = runner.call("check_answerability", {"question": "moons?", "documents": ["Nothing relevant here."]})
    assert override["result"]["answerability"] == "unanswerable"
    with pytest.raises(ToolError):
        runner.call("nope", {})
    with pytest.raises(ToolError):
        runner.call("clarify_query", {"question": "  "})


@pytest.mark.parametrize(
    "tool,args,adapter",
    [
        ("clarify_query", {"question": "Tell me about heart"}, "query_clarification"),
        ("detect_hallucination", {"response": "The heart pumps blood."}, "hallucination_detection"),
        ("generate_citations", {"answer": "The heart pumps blood."}, "citations"),
    ],
)
def test_each_tool_routes_to_its_adapter(tool, args, adapter):
    assert ToolRunner(B, ["The heart pumps blood."]).call(tool, args)["adapter"] == adapter
