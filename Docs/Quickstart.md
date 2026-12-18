# Quickstart

## 1. Install

```bash
bash .bob/skills/python-env/scripts/setup_env.sh .
```

Creates `.venv` with `uv` and installs `requirements.txt` (streamlit, httpx, python-dotenv, mcp 2.x, pytest). Re-run after editing `requirements.txt`.

## 2. Configure (optional)

```bash
cp .env.example .env
```

Defaults run everything offline: `MODE=simulator`, `FRONTIER_MODE=scripted`. See the variables below for live mode.

| Variable | Meaning |
|---|---|
| `MODE` | `simulator` (default) or `live` |
| `SWITCH_BASE_URL`, `SWITCH_MODEL`, `SWITCH_API_KEY` | live mode: vLLM OpenAI-compatible base URL (ending in `/v1`), served model id, API key |
| `FRONTIER_MODE` | `scripted` (default, offline stand-in) or `openai` |
| `FRONTIER_BASE_URL`, `FRONTIER_MODEL`, `FRONTIER_API_KEY` | any OpenAI-compatible chat endpoint with tool calling (hosted, llama.cpp, Ollama) |
| `REQUEST_TIMEOUT` | HTTP timeout in seconds |
| `APP_HOST`, `APP_PORT`, `APP_START_CMD` | used by `scripts/start.sh` (never port 5000 on macOS) |

## 3. Run the web app

```bash
scripts/start.sh      # prints "URL: http://localhost:8501"
scripts/stop.sh
```

Tabs: **How it works**, **A. Model routing**, **B. Task-specific adapters**, **C. Frontier + Granite Switch**. A yellow banner confirms SIMULATED mode.

## 4. Run from the terminal

```bash
.venv/bin/python cli.py route                          # Demo A
.venv/bin/python cli.py adapter                        # Demo B
.venv/bin/python cli.py agent --scenario hallucinated  # Demo C (ambiguous | unanswerable | hallucinated)
.venv/bin/python cli.py all                            # everything; JSON saved to output/<timestamp>_<cmd>.json
```

Text or Markdown files placed in `input/` (read recursively) replace the sample passages in Demo C and the MCP server.

### What to expect (simulator)

| Demo | Result |
|---|---|
| A | 12 of 12 sample turns routed as labelled: tickets and manager lookups skip routing, HR/finance/legal go to specialists, a prompt injection is blocked, a two-topic turn goes to both finance and HR |
| B | Each adapter prints its control token (for example `<|guardian-core|>`) and typed output; the Decision adapter prints a probability bar per option |
| C | Frontier alone: invents an answer or keeps an unsupported sentence. With Granite Switch tools: asks a clarifying question, declines the unanswerable question, or removes the unsupported sentence and cites the source |

## 5. MCP server

The four agent tools (`clarify_query`, `check_answerability`, `detect_hallucination`, `generate_citations`) are served over stdio:

```bash
.venv/bin/python mcp_server.py
```

Register it in an MCP client with a command entry such as the following (use your absolute project path; do not commit client config that holds secrets):

```json
{
  "mcpServers": {
    "granite-switch-demo": {
      "command": "/absolute/path/to/project/.venv/bin/python",
      "args": ["/absolute/path/to/project/mcp_server.py"]
    }
  }
}
```

Pass passages in each call's `documents` argument, or leave it empty to use the files in `input/`.

## 6. Live mode (real Granite Switch)

1. GPU host (CUDA): `pip install "granite-switch[vllm]"`, then `vllm serve ibm-granite/granite-switch-4.1-8b-preview --logprobs-mode raw_logprobs`. The vLLM line must be 0.26 to 0.32; the structured `/v1/systemone` route needs 0.32 (see `docs/DECISION_ADAPTERS.md` in the Granite Switch repository).
2. This machine: `uv pip install --python .venv/bin/python -r requirements-live.txt`.
3. Set `MODE=live`, `SWITCH_BASE_URL` and `SWITCH_MODEL` in `.env`, then run any command above. Misconfiguration prints `error: ...` and exits with code 2.

To check whether the local machine can host the model, run `scripts/hardware-check.sh`. It prints a JSON report (CPU, RAM, disk, NVIDIA GPU, VRAM, CUDA toolkit) and a recommendation. It exits 0 when capable and 1 otherwise; `MIN_VRAM_GB` (default 24) sets the VRAM threshold. On macOS the script needs access to `sysctl`, so CPU and RAM read as unknown or 0 inside a restrictive sandbox.

## 7. CUDA adaptation and technical documentation

- Open [`granite-switch-technical-documentation.html`](granite-switch-technical-documentation.html) in any browser (no network needed). It has architecture diagrams, code excerpts, a configuration reference, test counts and the CUDA guide.
- Regenerate it after changing code: `.venv/bin/python Docs/tools/build_docs.py` (excerpts are read from the real files; the build fails if an excerpt anchor moved).
- CUDA package: [`cuda-implementation/README.md`](cuda-implementation/README.md). On a GPU host, `scripts/cuda-serve.sh --profile 8b-single-gpu` prints the vLLM command and `scripts/cuda-build.sh` builds the optional C++/CUDA example. The `.cu` files were not compiled with nvcc or run on a GPU in this project.

## 8. Tests and cleanup

```bash
bash tests/run_tests.sh                               # unit tests
bash .bob/skills/test-gate/scripts/run_tests.sh .     # gate: tests pass and every module has a test
scripts/cleanup.sh --dry-run                          # then without --dry-run: removes .venv, __pycache__, .run
```
