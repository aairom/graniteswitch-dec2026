"""Tests for granite_demo.agent."""

import pytest

from granite_demo.agent import BLOG_REFERENCE, run_agent, run_alone
from granite_demo.frontier import ScriptedFrontier
from granite_demo.scenarios import AGENT_SCENARIOS
from granite_demo.simulator import SimulatorBackend
from granite_demo.tools import ToolRunner

B = SimulatorBackend()


@pytest.mark.parametrize(
    "scenario,tools_used,needle",
    [
        ("ambiguous", 1, "clarifying question"),
        ("unanswerable", 2, "can't answer"),
        ("hallucinated", 4, "[doc 0]"),
    ],
)
def test_agent_scenarios_with_scripted_frontier(scenario, tools_used, needle):
    sc = AGENT_SCENARIOS[scenario]
    trace = run_agent(ScriptedFrontier(sc), ToolRunner(B, sc["documents"]), sc, scenario)
    assert trace.tool_calls == tools_used and needle in trace.final_answer and trace.simulated
    assert trace.to_dict()["events"][-1]["kind"] == "final"


def test_hallucinated_scenario_removes_unsupported_sentence_and_alone_keeps_it():
    sc = AGENT_SCENARIOS["hallucinated"]
    trace = run_agent(ScriptedFrontier(sc), ToolRunner(B, sc["documents"]), sc)
    assert "fifth chamber" not in trace.final_answer
    assert "fifth chamber" in run_alone(ScriptedFrontier(sc), sc).final_answer


def test_unanswerable_alone_invents_but_with_switch_declines():
    sc = AGENT_SCENARIOS["unanswerable"]
    assert "Olympus" in run_alone(ScriptedFrontier(sc), sc).final_answer
    assert "Olympus" not in run_agent(ScriptedFrontier(sc), ToolRunner(B, sc["documents"]), sc).final_answer


def test_agent_step_limit_and_tool_error_are_reported():
    class Looping:
        name, simulated = "loop", True

        def chat(self, messages, tools):
            call = {"id": "1", "type": "function", "function": {"name": "bogus", "arguments": "{}"}}
            return {"role": "assistant", "content": None, "tool_calls": [call]}

    trace = run_agent(Looping(), ToolRunner(B), AGENT_SCENARIOS["ambiguous"], max_steps=3)
    assert "step limit" in trace.final_answer and trace.tool_calls == 3
    assert "error" in trace.events[0]["outcome"]


def test_blog_reference_numbers_are_the_cited_ones():
    assert BLOG_REFERENCE["overall"] == {"frontier_alone": 36.8, "with_granite_switch_8b": 48.8}
