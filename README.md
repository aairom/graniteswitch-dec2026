# Granite Switch Demo

A local demo of **Granite Switch** (IBM Research, [`generative-computing/granite-switch`](https://github.com/generative-computing/granite-switch)) built around the three themes of the [Granite Switch 4.1.2 blog post](https://research.ibm.com/blog/granite-switch-412-augmenting-frontier-models-with-granite-switch):

| Demo | Blog theme | What it shows |
|---|---|---|
| **A. Model routing** | AskIBM router | `guardian-core`, quick-action and router decisions from one small model, with per-option probabilities |
| **B. Task-specific adapters** | Adapter functions | Six adapters (guardian, query rewrite, answerability, clarification, hallucination detection, citations) plus the Decision adapter, each with its control token |
| **C. Frontier + Granite Switch** | "Phone a friend" | A frontier model calls four Granite Switch tools in its agent loop; the same tools are served over MCP |

> **Read this first: simulator vs. live.** Granite Switch needs a CUDA GPU (vLLM), so this app runs by default on an
> **offline simulator**: deterministic keyword heuristics that reproduce each adapter's *interface* (control token,
> typed output, per-option probabilities). The simulator says nothing about the quality of the real adapters, and every
> result is labelled **SIMULATED**. Set `MODE=live` to call a real Granite Switch vLLM server. Benchmark numbers shown
> in the UI (3.65 s vs 8.5 s routing, MT-RAG-UN scores) are **quoted from the blog**, not measured by this app.

## Quick start

```bash
bash .bob/skills/python-env/scripts/setup_env.sh .   # create .venv with uv, install requirements.txt
cp .env.example .env                                  # optional: defaults already run the simulator
scripts/start.sh                                      # prints the URL (default http://localhost:8501)
.venv/bin/python cli.py all                           # or run all demos in the terminal
```

More in [`Docs/Quickstart.md`](Docs/Quickstart.md); design in [`Docs/Architecture.md`](Docs/Architecture.md). A self-contained, end-user overview page (open it in any browser, no network needed) is in [`Docs/granite-switch-overview.html`](Docs/granite-switch-overview.html). The developer-oriented [`Docs/granite-switch-technical-documentation.html`](Docs/granite-switch-technical-documentation.html) (architecture diagrams, highlighted code excerpts, CUDA adaptation guide) is generated from the real sources with `.venv/bin/python Docs/tools/build_docs.py`; the CUDA code lives in [`Docs/cuda-implementation/`](Docs/cuda-implementation/README.md).

## Architecture

```mermaid
flowchart LR
    UI[Streamlit app.py] --> D[Demos: router, adapters, agent]
    CLI[cli.py] --> D
    MCP[mcp_server.py] --> T[ToolRunner]
    D --> T
    D --> B{SwitchBackend}
    T --> B
    B -->|MODE=simulator| S[SimulatorBackend]
    B -->|MODE=live| L[LiveBackend]
    L -->|/v1/systemone| V[vLLM + Granite Switch on GPU]
    L -->|Mellea| V
    D --> F{Frontier}
    F -->|scripted| FS[ScriptedFrontier]
    F -->|openai| FO[OpenAI-compatible endpoint]
```

## Workflow: one routed turn

```mermaid
flowchart TD
    A[User turn] --> G[guardian-core: jailbreak score]
    G -->|score >= 0.5| X[Blocked]
    G -->|safe| Q[decision: quick action?]
    Q -->|ticket or manager lookup| QA[Quick action]
    Q -->|none| R[decision: router]
    R --> S1[search_answer]
    R --> S2[One or more specialist agents]
```

## How each component demonstrates Granite Switch

| Component | File | Granite Switch capability shown |
|---|---|---|
| Backend contract | `granite_demo/backend.py` | One checkpoint, many adapter functions, each a typed call returning its control token |
| Simulator | `granite_demo/simulator.py` | Offline stand-in so the interface runs without a GPU |
| Live backend | `granite_demo/live.py` | Real calls: `/v1/systemone` (Decision adapter probabilities, `label_mass`) and Mellea wrappers for the other adapters |
| Router | `granite_demo/router.py` | Task-specific routing: guardian, quick action and router adapters composed in one turn |
| Adapter demo | `granite_demo/demos.py`, `scenarios.py` | Task-specific adapters and calibrated decisions |
| Tools and agent | `granite_demo/tools.py`, `agent.py`, `frontier.py` | Frontier model augmentation through native tool calling |
| MCP server | `mcp_server.py` | The same four tools exposed so any MCP client or agent can use Granite Switch |

## Live mode

1. On a CUDA GPU host: `pip install "granite-switch[vllm]"` then `vllm serve ibm-granite/granite-switch-4.1-8b-preview --logprobs-mode raw_logprobs` (see the Granite Switch README).
2. Here: `uv pip install --python .venv/bin/python -r requirements-live.txt` (Mellea).
3. In `.env`: `MODE=live`, `SWITCH_BASE_URL`, `SWITCH_MODEL`. Optionally `FRONTIER_MODE=openai` with `FRONTIER_BASE_URL` and `FRONTIER_MODEL` (a local llama.cpp or Ollama server works).

Live mode could not be validated against a real GPU server in this environment. Its HTTP and Mellea paths are covered by unit tests with a mocked transport and a fake Mellea; the Mellea call signatures follow the reference script in the Granite Switch repository (`tutorials/scripts/reference/run_adapter_generation_mellea.py`).

## Tests

```bash
bash tests/run_tests.sh        # 149 tests, offline
bash .bob/skills/test-gate/scripts/run_tests.sh .
```

## License

This demo is released under the **Apache License 2.0**, the same license as the upstream [Granite Switch](https://github.com/generative-computing/granite-switch/blob/main/LICENSE) project it demonstrates. Third-party dependencies keep their own licenses.
