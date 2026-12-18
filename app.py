"""Streamlit UI for the Granite Switch demo.  Run: .venv/bin/streamlit run app.py --server.port 8501"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from granite_demo.agent import BLOG_REFERENCE as AGENT_REFERENCE
from granite_demo.agent import run_agent, run_alone
from granite_demo.backend import BackendError
from granite_demo.config import ConfigError, load_settings
from granite_demo.demos import run_adapter, run_decision_sample
from granite_demo.factory import make_backend
from granite_demo.frontier import make_frontier
from granite_demo.io_utils import read_input_documents
from granite_demo.models import DecisionQuestion
from granite_demo.router import BLOG_REFERENCE as ROUTER_REFERENCE
from granite_demo.router import evaluate, route_turn
from granite_demo.scenarios import ADAPTER_SAMPLES, AGENT_SCENARIOS, DECISION_SAMPLE, ROUTING_TURNS
from granite_demo.tools import TOOL_SCHEMAS, ToolRunner

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Granite Switch demo", layout="wide")
st.title("Granite Switch demo")
st.caption("Build AI models like you build software: one checkpoint, many adapter functions.")

try:
    settings = load_settings()
    backend = make_backend(settings)
except (ConfigError, BackendError) as exc:
    st.error(f"Configuration problem: {exc}")
    st.stop()

if backend.simulated:
    st.warning(
        "SIMULATED mode: offline keyword heuristics stand in for the adapters. Granite Switch needs a CUDA GPU; "
        "set MODE=live in .env to use a real vLLM server. Results show the interface, not model quality."
    )
else:
    st.success("LIVE mode: calls go to your Granite Switch vLLM server.")

tab_how, tab_route, tab_adapt, tab_agent = st.tabs(
    ["How it works", "A. Model routing", "B. Task-specific adapters", "C. Frontier + Granite Switch"]
)

with tab_how:
    st.markdown(
        """
**Adapter functions.** A LoRA adapter trained to a specific input/output contract (a score, a decision, a rewritten query).

**Control tokens.** Each adapter has one (for example `<|guardian-core|>`, `<|query_rewrite|>`). Placing it in the
input activates that adapter's weights from that position on.

**Activated LoRA (aLoRA) and a shared KV cache.** All adapters are trained against one normalized KV cache, so a
single deployment serves many capabilities and the earlier prefill is reused instead of recomputed.

**This app.** Tabs A-C map to the three themes of the Granite Switch 4.1.2 release blog:
routing decisions, task-specific adapters, and augmenting a frontier model through tool calls.
"""
    )
    st.dataframe(
        [{"adapter": k, "control token": f"<|{k}|>", "what it does": v["description"]} for k, v in ADAPTER_SAMPLES.items()]
        + [{"adapter": "decision", "control token": "<|decision|>", "what it does": "Calibrated probability for every option of a labelled question (vLLM /v1/systemone)."}],
        width="stretch",
        hide_index=True,
    )

with tab_route:
    st.subheader("Route a turn: guardian -> quick action -> router")
    st.caption("AskIBM-style: three adapter functions of one small model replace a separate frontier routing call.")
    turn = st.text_input("User turn", ROUTING_TURNS[4]["turn"])
    if st.button("Route", key="route"):
        res = route_turn(backend, turn)
        st.metric("Decision", res.decision)
        st.dataframe(
            [{"step": s.adapter, "control token": s.control_token, "output": json.dumps(s.output), "ms": round(s.latency_ms, 2)} for s in res.steps],
            width="stretch",
            hide_index=True,
        )
    if st.button("Evaluate on the 12 labelled sample turns", key="eval"):
        rep = evaluate(backend, ROUTING_TURNS)
        st.metric("Matches the expected decision", f"{rep['correct']} / {rep['total']}")
        st.dataframe(
            [{"decision": r["decision"], "expected": r["expected"], "ok": r["correct"], "ms": round(r["total_latency_ms"], 2), "turn": r["turn"]} for r in rep["rows"]],
            width="stretch",
            hide_index=True,
        )
    st.info(
        f"Cited from the IBM blog (not measured by this app): a full Granite Switch turn took {ROUTER_REFERENCE['granite_switch_turn_median_s']} s "
        f"at the median versus {ROUTER_REFERENCE['frontier_routing_call_median_s']} s for a frontier routing call alone "
        f"({ROUTER_REFERENCE['speedup']}). Setup: {ROUTER_REFERENCE['setup']}."
    )

with tab_adapt:
    st.subheader("Task-specific adapter functions")
    name = st.selectbox("Adapter", list(ADAPTER_SAMPLES))
    sample = ADAPTER_SAMPLES[name]
    st.caption(sample["description"])
    raw = st.text_area("Inputs (JSON)", json.dumps(sample["inputs"], indent=2), height=200, key=f"in_{name}")
    if st.button("Run adapter"):
        try:
            call = run_adapter(backend, name, json.loads(raw))
            st.write(f"Control token `{call.control_token}` - {call.latency_ms:.2f} ms")
            st.json(call.output)
        except (ValueError, KeyError, BackendError) as exc:
            st.error(f"Could not run the adapter: {exc!r}")
    st.divider()
    st.subheader("Decision adapter: a calibrated probability per option")
    state = st.text_input("State", DECISION_SAMPLE["state"])
    instr = st.text_input("Question", DECISION_SAMPLE["instructions"])
    opts = st.text_area("Options (one per line, name: description)", "payments: Payout failures and refunds\naccount: Login and account access\nother:")
    if st.button("Ask the Decision adapter"):
        options = {}
        for line in filter(None, (l.strip() for l in opts.splitlines())):
            key, _, desc = line.partition(":")
            options[key.strip()] = desc.strip() or None
        if len(options) < 2:
            st.error("Provide at least two options.")
        else:
            try:
                call = run_decision_sample(backend, state, DecisionQuestion("q", instr, options))
                st.bar_chart(call.output["probabilities"])
                st.json(call.output)
            except BackendError as exc:
                st.error(str(exc))

with tab_agent:
    st.subheader("A frontier model that phones a friend")
    st.caption("The frontier model calls four Granite Switch tools during its agent loop (the same tools the MCP server exposes).")
    key = st.selectbox("Scenario", list(AGENT_SCENARIOS), format_func=lambda k: AGENT_SCENARIOS[k]["label"])
    sc = AGENT_SCENARIOS[key]
    st.text(f"Question: {sc['question']}")
    if st.button("Run agent"):
        try:
            frontier = make_frontier(settings, sc)
            docs = read_input_documents(ROOT / "input") or sc["documents"]
            alone = run_alone(frontier, sc, key)
            trace = run_agent(frontier, ToolRunner(backend, docs), sc, key)
        except BackendError as exc:
            st.error(str(exc))
        else:
            left, right = st.columns(2)
            left.markdown(f"**{frontier.name} alone**")
            left.write(alone.final_answer)
            right.markdown("**With Granite Switch tools**")
            for ev in trace.events:
                if ev["kind"] == "tool":
                    right.code(f"{ev['name']}({json.dumps(ev['arguments'])[:90]})\n-> {json.dumps(ev['outcome'].get('result', ev['outcome']))[:300]}")
            right.write(trace.final_answer)
            if trace.simulated:
                st.caption("SIMULATED: scripted frontier stand-in and/or heuristic adapters.")
    with st.expander("Tool schemas (OpenAI tool-calling format)"):
        st.json(TOOL_SCHEMAS)
    ref = AGENT_REFERENCE
    st.info(
        "Cited from the IBM blog (MT-RAG-UN, 507 conversations; not measured by this app): Claude Opus 5.5 alone scored "
        f"{ref['overall']['frontier_alone']} overall, and {ref['overall']['with_granite_switch_8b']} with Granite Switch 8B; "
        f"faithfulness {ref['faithfulness']['frontier_alone']} -> {ref['faithfulness']['with_granite_switch_8b']}."
    )
