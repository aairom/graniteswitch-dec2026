# Granite Switch Demo Application - Plan

## Overview

Build a local Streamlit app plus CLI that demonstrates the Granite Switch 4.1.2 capabilities described in the IBM Research blog (17 Dec 2026) and the `generative-computing/granite-switch` repository (Apache-2.0).

Facts the demo must reflect (all taken from the blog, `README.md`, `docs/DECISION_ADAPTERS.md` and `tutorials/` in `_sources/granite-switch-main.zip`):
- One Granite Switch checkpoint embeds many adapter functions (aLoRA) that share a KV cache and activate through control tokens.
- Decision adapter: a labelled question returns a calibrated probability per option via vLLM `/v1/systemone` (vLLM 0.32, `--logprobs-mode raw_logprobs`); `diagnostics.<question>.label_mass` shows whether the adapter is active.
- AskIBM routing: quick-action + router + guardian adapters in one model. Blog figures: 3.65 s vs 8.5 s median (2.3x faster), +3.5% footprint, 85% agreement with Claude on answer-or-route.
- "Phone a friend": the agent adapters (query clarification, answerability, hallucination detection, citation generation) are exposed as tools to a frontier model. Blog figures on MT-RAG-UN: overall 36.8 to 48.8, faithfulness 67.9 to 84.8, clarifying questions asked in 67 of 78 ambiguous conversations vs 31 alone.
- Mellea is the recommended client. Verified call signatures from `tutorials/scripts/reference/run_adapter_generation_mellea.py`:
  `OpenAIBackend(model_id, base_url, api_key)` then `register_embedded_adapter_model`, `guardian_check(ctx, backend, criteria, target_role="user")`, `rag.rewrite_question`, `rag.check_answerability`, `rag.clarify_query`, `rag.find_citations`, `rag.flag_hallucinated_content`.

## Decisions confirmed with the user

- Dual mode. Default is an offline simulator that runs on this Mac (Granite Switch needs a CUDA GPU). Live mode points at a remote vLLM Granite Switch endpoint and any OpenAI-compatible frontier model, configured in `.env`. llama.cpp or Ollama can act as the frontier model.
- Honesty rules: simulator output is labelled "SIMULATED" in the UI and CLI. Blog benchmark numbers are shown only as cited reference figures with their source, never presented as measured by this app. The app measures its own latency only in live mode.

## Architecture (chat-only diagram, not in the plan file)

User message -> Guardian screen -> Quick-action check -> Router decision -> (direct answer | specialist agent | frontier model with Granite Switch tools). All steps go through one `SwitchBackend` interface with two implementations (simulator, live).

## Proposed layout (project root, per `project-structure.md`)

`granite_demo/` (config, backends, router, tools, scenarios, frontier), `app.py` (Streamlit), `cli.py`, `mcp_server.py`, `tests/`, `scripts/`, `Docs/`, `.env.example`, `requirements.txt`, `.gitignore`, `README.md`.

## Sub-Tasks

### 1. Project scaffold and configuration
- **Intent**: Establish layout, environment, and secrets handling per project rules.
- **Expected Outcomes**: `.venv` created with uv, `.gitignore` in place, `.env.example` documents all variables, config loader reads `.env` with no hard-coded URLs or keys.
- **Todo List**:
  1. Run `git-hygiene` skill for `.gitignore`; create `input/` and `output/` with `.gitkeep`.
  2. Create `requirements.txt` (streamlit, httpx, python-dotenv, pytest; mellea as an optional live-mode extra) and sync with `python-env` skill via uv.
  3. Write `.env.example` (`MODE`, `SWITCH_BASE_URL`, `SWITCH_MODEL`, `FRONTIER_BASE_URL`, `FRONTIER_MODEL`, `FRONTIER_API_KEY`, ports not 5000).
  4. Write `granite_demo/config.py`.
- **Relevant Context**: `.bob/skills/python-env`, `git-hygiene`, `secure-config`; `.bob/rules/local-llm.md` (read frontier URL from `.env`, check `lsof -i :8080 -i :9931`); `macos.md` (avoid port 5000).
- **Status**: [x] done

### 2. Backend interface and offline simulator
- **Intent**: Define the contract every demo uses and make the app runnable without a GPU.
- **Expected Outcomes**: A `SwitchBackend` interface covering: `decide(state, questions)` returning per-option probabilities, `guardian(message, criteria)`, `rewrite_query`, `check_answerability`, `clarify`, `detect_hallucination`, `find_citations`. A deterministic rule/keyword simulator implements it, with simulated latencies clearly flagged.
- **Todo List**:
  1. Define dataclasses for results (probabilities, label_mass, adapter used, simulated flag, latency).
  2. Implement the simulator with simple lexical heuristics (keyword scoring, softmax for probabilities, sentence overlap for citations and hallucination).
  3. Keep adapter names aligned with the repo (decision, guardian-core, query_rewrite, answerability, query_clarification, hallucination_detection, citations).
- **Relevant Context**: `docs/DECISION_ADAPTERS.md` (question types `choice`, `noul`, `score`; option limits), `docs/adapter_catalog.html`.
- **Status**: [x] done

### 3. Live backend (Granite Switch via vLLM + Mellea)
- **Intent**: Let the same demos call a real Granite Switch server.
- **Expected Outcomes**: Live backend uses Mellea for RAG and guardian adapters and plain HTTP for `/v1/systemone`; a startup health check reports clear errors and falls back to the simulator only when the user asks.
- **Todo List**:
  1. Implement Mellea-based methods using the verified signatures listed above.
  2. Implement `/v1/systemone` call with the request shape from `DECISION_ADAPTERS.md` section 4 (`state`, `questions` with `type`, `instructions`, `criteria`). The response schema is not fully documented in the zip, so confirm it against the vLLM 0.32 docs or a live server before coding the parser; read `diagnostics.<q>.label_mass`.
  3. Measure wall-clock latency per call.
- **Relevant Context**: `tutorials/guides/mellea_with_granite_switch.md`, `tutorials/PREREQUISITES.md`, `src/granite_switch/vllm/structured_decisions.py`.
- **Status**: [x] done

### 4. Demo A - Model routing (AskIBM-style)
- **Intent**: Show a small Switch model making fast routing decisions: quick action vs direct answer vs specialist agent, with a guardian screen.
- **Expected Outcomes**: Router takes a user turn and returns guardian verdict, quick-action decision, route with probabilities, and per-step latency. A sample set of about 12 labelled turns (IT ticket, look up manager, policy question, HR/finance specialist, prompt injection). A reference panel quotes the blog's 3.65 s vs 8.5 s result as a cited figure.
- **Todo List**:
  1. Implement `router.py` using the `decide` and `guardian` backend methods.
  2. Add scenario data file for routing turns with expected labels.
  3. Optional: compare against the configured frontier model doing the same routing, in live mode only.
- **Relevant Context**: Blog section "Granite Switch Decisions as a router in AskIBM".
- **Status**: [x] done

### 5. Demo B - Task-specific adapters and calibrated decisions
- **Intent**: Show individual adapter functions and the Decision adapter's per-option probabilities (task-specific optimisation).
- **Expected Outcomes**: UI/CLI panel where the user picks an adapter (guardian harm/jailbreak, query rewrite, answerability, citations, hallucination detection, decision on a custom question) and sees input, output, and which control token/adapter handled it.
- **Todo List**:
  1. Build an adapter registry with name, description, and sample inputs.
  2. Add a ticket-triage decision example matching the `DECISION_ADAPTERS.md` curl sample.
- **Relevant Context**: `README.md` adapter catalog link; `run_adapter_generation_mellea.py` sample documents.
- **Status**: [x] done

### 6. Demo C - Frontier model augmentation ("phone a friend")
- **Intent**: Show a frontier model calling Granite Switch as tools during an agent loop.
- **Expected Outcomes**: Four tool definitions (clarify_query, check_answerability, detect_hallucination, generate_citations) in OpenAI tool-calling format; a loop that lets an OpenAI-compatible frontier model call them. A scripted offline "frontier" stub makes the flow runnable without any model, flagged as SIMULATED. Scenarios: ambiguous question, unanswerable question, answerable question with a hallucinated draft. A side-by-side "frontier alone vs frontier + Switch" trace is shown; the blog's MT-RAG-UN numbers appear only as a cited reference.
- **Todo List**:
  1. Implement `tools.py` (schemas plus dispatcher to `SwitchBackend`).
  2. Implement `frontier.py` (OpenAI-compatible chat client via httpx, plus scripted stub).
  3. Implement the agent loop with a max-iteration guard and full trace output.
  4. The blog's own MCP server lives in an IBM-internal repo (`github.ibm.com/kndtran/granite-switch-mcp-external`) and is not reproduced. The demo's in-process tools are exposed through its own MCP wrapper in sub-task 7.
- **Relevant Context**: Blog section "Granite Switch as a tool for closed frontier models".
- **Status**: [x] done

### 7. MCP server wrapper for the four agent tools
- **Intent**: Reproduce the blog's pattern where any tool-calling model or agent reaches Granite Switch functions through MCP.
- **Expected Outcomes**: `mcp_server.py` runs a local stdio MCP server exposing clarify_query, check_answerability, detect_hallucination, and generate_citations, delegating to the same `SwitchBackend` and tool dispatcher from sub-task 6 (no duplicated logic). Backend mode (simulator or live) comes from `.env`; tool results carry the SIMULATED flag. It can be registered in an MCP client such as Bob via a documented config snippet (not committed, since `.bob/mcp.json` is git-ignored).
- **Todo List**:
  1. Add the official `mcp` Python SDK to `requirements.txt`; confirm the current server API (FastMCP style) against its docs before coding.
  2. Register the four tools from the shared tool schemas and dispatcher.
  3. Document the run command and client config in `Docs/Quickstart.md`.
  4. Test by calling the registered tool functions directly and, if the SDK allows, via an in-memory client session.
- **Relevant Context**: Sub-task 6 `tools.py`; blog section "Granite Switch as a tool for closed frontier models".
- **Status**: [x] done

### 8. User interface and CLI
- **Intent**: Make everything runnable and explorable.
- **Expected Outcomes**: `streamlit run app.py` shows a mode banner (SIMULATED or LIVE), three demo tabs plus a "How it works" tab (control tokens, shared KV cache, aLoRA). `cli.py` offers `route`, `adapter`, `agent`, and `all` commands writing timestamped results to `output/` per `io-folders`.
- **Todo List**:
  1. Build Streamlit app (open-source, local only, no cloud dependency, non-5000 port).
  2. Build CLI.
  3. Read optional input documents recursively from `input/` for the RAG demos.
- **Relevant Context**: `.bob/rules/ui.md`, `.bob/skills/io-folders`.
- **Status**: [x] done

### 9. Tests
- **Intent**: Verify every module per `unit-test.md`.
- **Expected Outcomes**: pytest suite covering the simulator, router labels on the sample turns, tool dispatcher, agent loop with the stub frontier, MCP tool wrappers, config loading, and live backend with mocked HTTP; `test-gate` exits 0.
- **Todo List**:
  1. Write tests alongside each module.
  2. Run the `test-gate` skill.
- **Relevant Context**: `.bob/skills/test-gate`.
- **Status**: [x] done

### 10. Scripts, docs, and compliance
- **Intent**: Satisfy mandatory project deliverables.
- **Expected Outcomes**: `scripts/start.sh`, `stop.sh`, `cleanup.sh` (executable); `README.md` with Mermaid architecture and workflow diagrams and License section (Apache-2.0 for the demo, noting upstream Granite Switch is Apache-2.0); `Docs/Quickstart.md` and `Docs/Architecture.md`, including usage examples, a component-to-capability table, and a live-mode setup guide (vLLM serve command, `.env` values). Secret scan and `project-audit` pass.
- **Todo List**:
  1. Run `project-lifecycle-scripts` and `project-docs` skills.
  2. Run `secure-config` scan and `project-audit`.
- **Relevant Context**: `.bob/skills/project-docs`, `project-lifecycle-scripts`, `secure-config`, `project-audit`.
- **Status**: [x] done

## Open risks
- The `/v1/systemone` response format must be confirmed before the live parser is written (Sub-task 3).
- Simulator uses heuristics, so its probabilities illustrate the interface, not model quality. This is stated in the UI and docs.
- Live mode cannot be validated on this Mac; it is verified by mocked-HTTP tests only unless the user supplies an endpoint.
