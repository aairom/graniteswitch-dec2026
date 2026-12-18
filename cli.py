"""Command-line entry point for the Granite Switch demo.

    .venv/bin/python cli.py route            # Demo A: guardian -> quick action -> router
    .venv/bin/python cli.py adapter          # Demo B: every task-specific adapter + the Decision adapter
    .venv/bin/python cli.py agent            # Demo C: frontier model + Granite Switch tools
    .venv/bin/python cli.py all              # everything; each run is saved to output/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

from granite_demo.agent import BLOG_REFERENCE as AGENT_REFERENCE
from granite_demo.agent import run_agent, run_alone
from granite_demo.backend import BackendError, SwitchBackend
from granite_demo.config import ConfigError, Settings, load_settings
from granite_demo.demos import run_adapter_samples, run_decision_sample
from granite_demo.factory import make_backend
from granite_demo.frontier import make_frontier
from granite_demo.io_utils import read_input_documents, write_output
from granite_demo.router import BLOG_REFERENCE as ROUTER_REFERENCE
from granite_demo.router import evaluate
from granite_demo.scenarios import AGENT_SCENARIOS, ROUTING_TURNS
from granite_demo.tools import ToolRunner

ROOT = Path(__file__).resolve().parent


def banner(backend: SwitchBackend) -> str:
    if backend.simulated:
        return "[SIMULATED] offline heuristics, no Granite Switch model is running (set MODE=live in .env for a real server)"
    return "[LIVE] Granite Switch via vLLM"


def cmd_route(backend: SwitchBackend, settings: Settings) -> dict[str, Any]:
    report = evaluate(backend, ROUTING_TURNS)
    print(f"\n== Demo A: model routing ==  accuracy {report['correct']}/{report['total']}")
    for row in report["rows"]:
        mark = "ok  " if row["correct"] else "MISS"
        print(f" {mark} {row['decision']:<26} {row['total_latency_ms']:>8.2f} ms  {row['turn'][:60]}")
    ref = ROUTER_REFERENCE
    print(
        f"\n Reference (IBM blog, not measured here): full Granite Switch turn {ref['granite_switch_turn_median_s']} s vs "
        f"{ref['frontier_routing_call_median_s']} s for a frontier routing call alone ({ref['speedup']})."
    )
    return report


def cmd_adapter(backend: SwitchBackend, settings: Settings) -> dict[str, Any]:
    print("\n== Demo B: task-specific adapter functions ==")
    results = run_adapter_samples(backend)
    for name, call in results.items():
        print(f"\n {name}  {call.control_token}  ({call.latency_ms:.2f} ms)\n   -> {call.output}")
    decision = run_decision_sample(backend)
    print(f"\n decision  {decision.control_token}  ({decision.latency_ms:.2f} ms)")
    for opt, p in sorted(decision.output["probabilities"].items(), key=lambda kv: -kv[1]):
        print(f"   {opt:<10} {p:.3f} {'#' * int(p * 30)}")
    return {"adapters": {k: v.to_dict() for k, v in results.items()}, "decision": decision.to_dict()}


def cmd_agent(backend: SwitchBackend, settings: Settings, scenario_name: Optional[str] = None) -> dict[str, Any]:
    print("\n== Demo C: frontier model + Granite Switch tools ==")
    out: dict[str, Any] = {"traces": [], "blog_reference": AGENT_REFERENCE}
    docs = read_input_documents(ROOT / "input")
    names = [scenario_name] if scenario_name else list(AGENT_SCENARIOS)
    for name in names:
        sc = AGENT_SCENARIOS[name]
        frontier = make_frontier(settings, sc)
        alone = run_alone(frontier, sc, name)
        trace = run_agent(frontier, ToolRunner(backend, docs or sc["documents"]), sc, name)
        print(f"\n [{name}] {sc['label']}  (frontier: {frontier.name}{' SIMULATED' if trace.simulated else ''})")
        print(f"   alone      : {alone.final_answer}")
        for ev in trace.events:
            if ev["kind"] == "tool":
                print(f"   tool call  : {ev['name']} -> {ev['outcome'].get('result', ev['outcome'])}")
        print(f"   + Switch   : {trace.final_answer}")
        out["traces"].append({"alone": alone.to_dict(), "with_switch": trace.to_dict()})
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Granite Switch demo")
    p.add_argument("command", choices=["route", "adapter", "agent", "all"])
    p.add_argument("--scenario", choices=list(AGENT_SCENARIOS), help="agent command only: run a single scenario")
    p.add_argument("--no-save", action="store_true", help="do not write the result JSON to output/")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings()
        backend = make_backend(settings)
        print(banner(backend))
        results: dict[str, Any] = {"backend": backend.name, "simulated": backend.simulated}
        if args.command in ("route", "all"):
            results["route"] = cmd_route(backend, settings)
        if args.command in ("adapter", "all"):
            results["adapter"] = cmd_adapter(backend, settings)
        if args.command in ("agent", "all"):
            results["agent"] = cmd_agent(backend, settings, args.scenario)
    except (ConfigError, BackendError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not args.no_save:
        path = write_output(ROOT / "output", args.command, results)
        print(f"\nsaved {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
