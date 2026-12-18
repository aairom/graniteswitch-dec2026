# Architecture

## Goals

1. Demonstrate the three themes of the Granite Switch 4.1.2 release (routing, task-specific adapters, frontier augmentation) with working code.
2. Run anywhere: an offline simulator is the default, since Granite Switch needs a CUDA GPU.
3. Keep one implementation of each behaviour: the UI, CLI, agent loop and MCP server all go through the same backend interface and the same `ToolRunner`.

## Component flow

```mermaid
flowchart TD
    subgraph Entry points
        APP[app.py Streamlit]
        CLI[cli.py]
        MCP[mcp_server.py stdio MCP]
    end
    subgraph granite_demo
        CFG[config.py .env settings]
        FAC[factory.py make_backend]
        RT[router.py guardian, quick action, router]
        DM[demos.py adapter helpers]
        AG[agent.py tool-calling loop]
        TL[tools.py schemas and ToolRunner]
        FR[frontier.py clients]
        SC[scenarios.py sample data]
        IO[io_utils.py input and output]
    end
    BE{{backend.py SwitchBackend}}
    SIM[simulator.py heuristics, offline]
    LIVE[live.py HTTP and Mellea]
    GPU[(vLLM + Granite Switch, CUDA GPU)]
    FE[(OpenAI-compatible frontier endpoint)]

    APP --> CFG
    CLI --> CFG
    MCP --> CFG
    CFG --> FAC
    APP --> RT
    CLI --> RT
    APP --> DM
    CLI --> DM
    APP --> AG
    CLI --> AG
    MCP --> TL
    AG --> TL
    AG --> FR
    RT --> BE
    DM --> BE
    TL --> BE
    FAC --> BE
    BE --> SIM
    BE --> LIVE
    LIVE --> GPU
    FR -->|FRONTIER_MODE=openai| FE
    CLI --> IO
    APP --> IO
    MCP --> IO
    RT --> SC
    DM --> SC
    AG --> SC
```

## The backend contract

`SwitchBackend` (`backend.py`) has one method per adapter function and every method returns an `AdapterCall` (`models.py`): adapter name, derived control token (`<|name|>`), typed output, measured latency, and a `simulated` flag.

| Method | Adapter | Live implementation |
|---|---|---|
| `decide` | `decision` | `POST {SWITCH_BASE_URL}/systemone` (vLLM structured decisions); reads `answers.<id>.probabilities` and `diagnostics.<id>.label_mass` |
| `guardian` | `guardian-core` | Mellea `guardian_check(ctx, backend, criteria, target_role="user")` |
| `rewrite_query` | `query_rewrite` | Mellea `rag.rewrite_question` |
| `check_answerability` | `answerability` | Mellea `rag.check_answerability` |
| `clarify` | `query_clarification` | Mellea `rag.clarify_query` |
| `detect_hallucination` | `hallucination_detection` | Mellea `rag.flag_hallucinated_content` |
| `find_citations` | `citations` | Mellea `rag.find_citations` |

The simulator implements the same methods with deterministic keyword logic (`text.py` helpers). Latencies it reports time local Python only and must not be read as model latency.

## Demo A: routing (`router.py`)

```mermaid
sequenceDiagram
    participant U as User turn
    participant R as route_turn
    participant B as SwitchBackend
    U->>R: text
    R->>B: guardian(text, jailbreak)
    B-->>R: score
    alt score >= 0.5
        R-->>U: blocked
    else safe
        R->>B: decide(text, quick_action)
        B-->>R: create_ticket, lookup_manager or none
        alt quick action
            R-->>U: quick action
        else none
            R->>B: decide(text, router)
            B-->>R: probabilities
            R-->>U: top route plus any specialist at p >= 0.25
        end
    end
```

On a real Granite Switch model the three adapters share one prompt cache (aLoRA), which is the source of the latency advantage the blog reports. The app does not claim a measured speedup; it quotes the blog's figures.

## Demo C: frontier augmentation (`agent.py`, `tools.py`, `frontier.py`)

```mermaid
sequenceDiagram
    participant F as Frontier model
    participant L as run_agent loop
    participant T as ToolRunner
    participant B as SwitchBackend
    L->>F: system prompt, passages, question, tool schemas
    loop until no tool call or max_steps
        F-->>L: tool_calls
        L->>T: call(name, arguments)
        T->>B: adapter method
        B-->>T: AdapterCall
        T-->>L: result JSON
        L->>F: tool message
    end
    F-->>L: final answer
```

- `ScriptedFrontier` follows a fixed policy (clarify, answerable, check draft, cite). It is not a language model; it keeps the flow runnable offline and is flagged SIMULATED.
- `OpenAIFrontier` posts to `{FRONTIER_BASE_URL}/chat/completions` with the tool schemas.
- Tool failures are returned to the model as an error result, and the loop stops at `max_steps`.

## MCP server (`mcp_server.py`)

Built on the `mcp` 2.x SDK (`MCPServer`, stdio). Each tool delegates to `ToolRunner.call`, so the MCP path and the in-process agent share logic. The IBM blog's own MCP server lives in an IBM-internal repository and is not reproduced here.

## Configuration and security

- All endpoints, models and keys come from `.env` (`config.py`); `.env.example` lists every variable. `.env` is git-ignored.
- Caller text is sent to Granite Switch as data. The Granite Switch Decision adapter escapes caller text on the server side (see `docs/DECISION_ADAPTERS.md`).
- The app has no cloud dependency in its default mode.

## Input and output

- `input/`: `.txt` and `.md` files read recursively; they replace the sample passages for Demo C and the MCP server.
- `output/`: CLI runs write `YYYYmmdd_HHMMSS_<command>.json`.

## Testing strategy

149 offline tests in `tests/`, one test file per module (including the CUDA package helpers and the documentation builder). Live HTTP paths use `httpx.MockTransport`, the Mellea paths use an injected fake, the MCP server is exercised in-process, and the Streamlit app runs headless with `AppTest`. A real GPU server was not available, so live mode is not integration-tested.

## Documentation pipeline and CUDA package

`Docs/tools/build_docs.py` expands `Docs/tools/technical-documentation.template.html` into the self-contained `Docs/granite-switch-technical-documentation.html`. Python excerpts are located with `ast`, other excerpts by line range plus a text anchor, and Pygments highlights them at build time; the generated serve commands come from `gs_cuda.serve_plan`, and the test counts from `pytest --collect-only`. An unresolved placeholder or a moved anchor stops the build.

```mermaid
flowchart LR
    T[template.html] --> B[build_docs.py]
    S[source files] --> B
    P[profiles.json / gs_cuda] --> B
    C[pytest --collect-only] --> B
    B --> H[granite-switch-technical-documentation.html]
```

`Docs/cuda-implementation/` holds the GPU-host material: `gs_cuda` (preflight, serve plan, benchmark client), a C++/CUDA example with a CPU reference, CMake files and a Containerfile. Granite Switch needs no custom CUDA to run; its GPU kernels ship upstream.

