"""Tests for granite_demo.frontier."""

import json

import httpx
import pytest

from granite_demo.backend import BackendError
from granite_demo.config import load_settings
from granite_demo.frontier import OpenAIFrontier, ScriptedFrontier, make_frontier
from granite_demo.scenarios import AGENT_SCENARIOS
from granite_demo.tools import TOOL_SCHEMAS


def _mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openai_frontier_posts_tools_and_parses_message():
    seen = {}

    def handler(request):
        seen.update(url=str(request.url), body=json.loads(request.content), auth=request.headers.get("authorization"))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "hi"}}]})

    s = load_settings({"FRONTIER_MODE": "openai", "FRONTIER_BASE_URL": "http://f/v1/", "FRONTIER_MODEL": "m", "FRONTIER_API_KEY": "k"})
    msg = OpenAIFrontier(s, _mock_client(handler)).chat([{"role": "user", "content": "x"}], TOOL_SCHEMAS)
    assert msg["content"] == "hi" and seen["url"] == "http://f/v1/chat/completions"
    assert seen["body"]["tools"] == TOOL_SCHEMAS and seen["auth"] == "Bearer k"


def test_openai_frontier_without_key_or_tools_sends_no_auth_and_no_tools():
    seen = {}

    def handler(request):
        seen.update(body=json.loads(request.content), auth=request.headers.get("authorization"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    s = load_settings({"FRONTIER_MODE": "openai", "FRONTIER_BASE_URL": "http://f/v1", "FRONTIER_MODEL": "m"})
    OpenAIFrontier(s, _mock_client(handler)).chat([], None)
    assert "tools" not in seen["body"] and seen["auth"] is None


def test_openai_frontier_errors():
    s = load_settings({"FRONTIER_MODE": "openai", "FRONTIER_BASE_URL": "http://f/v1", "FRONTIER_MODEL": "m"})
    with pytest.raises(BackendError):
        OpenAIFrontier(load_settings({"FRONTIER_MODE": "openai"}))
    with pytest.raises(BackendError):
        OpenAIFrontier(s, _mock_client(lambda r: httpx.Response(500))).chat([], None)
    with pytest.raises(BackendError):
        OpenAIFrontier(s, _mock_client(lambda r: httpx.Response(200, json={"oops": 1}))).chat([], None)


def test_make_frontier_selects_by_mode():
    sc = AGENT_SCENARIOS["ambiguous"]
    assert isinstance(make_frontier(load_settings({}), sc), ScriptedFrontier)
    s = load_settings({"FRONTIER_MODE": "openai", "FRONTIER_BASE_URL": "http://f", "FRONTIER_MODEL": "m"})
    assert isinstance(make_frontier(s, sc), OpenAIFrontier)


def test_scripted_frontier_alone_answers_without_tools_and_first_step_is_clarify():
    sc = AGENT_SCENARIOS["ambiguous"]
    f = ScriptedFrontier(sc)
    assert f.chat([], None)["content"] == sc["alone_answer"]
    first = f.chat([], TOOL_SCHEMAS)
    assert first["tool_calls"][0]["function"]["name"] == "clarify_query"
