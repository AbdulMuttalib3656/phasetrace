# PHASETRACE Architecture

```mermaid
flowchart LR
    UI[Mission-control UI] -->|REST| API[FastAPI control plane<br/>auth · rate limit · CSP]
    EXT[External agent<br/>HTTP / Python SDK] -->|events| API
    API --> MS[MissionService<br/>state · policy · concurrency]
    API --> AD[Adapter service]
    MS --> AR[AgentRunner<br/>bounded prompt · hooks]
    AR -->|decide| P{Provider}
    P --> G[GroqProvider<br/>function calling]
    P --> R[ReferenceProvider<br/>deterministic demo]
    AR -->|tool calls| EX{Executor}
    EX --> L[Local subprocess sandbox<br/>scrubbed env · timeouts]
    EX --> D[Docker sandbox<br/>no network · read-only · cap-drop ALL]
    AR -->|events| LC[Lifecycle + abnormal-event rules]
    LC -->|abnormal| RA[Reliability assessment<br/>prediction-time features only]
    AD --> RA
    RA --> POL[Intervention policy<br/>CONTINUE · CHANGE_STRATEGY · ASK_USER · STOP]
    POL -->|guidance / pause / stop| AR
    MS -->|after run| EV[Independent evaluator<br/>hidden, integrity-hashed tests]
    EV --> EP[Episodes + targets]
    MS & AD & RA & EV & EP --> DB[(SQLite · WAL)]
    DB --> RS[Research pipeline<br/>REAL_GROQ only · grouped splits]
```

## Modules

| Module | Responsibility |
|---|---|
| `api.py` | HTTP surface, API-key auth, rate limiting, security headers, error mapping |
| `missions.py` | Mission lifecycle, intervention policy hooks, concurrency cap, restart recovery, finalisation |
| `agent.py` | The shared agent loop: bounded history, tool execution, lifecycle phases, hook points |
| `providers.py` | Groq (native tool calling, retry/backoff), deterministic reference agent, mock |
| `tools.py` / `execution.py` | Workspace tools; local subprocess sandbox and Docker sandbox executors |
| `reliability.py` | Runtime assessment shared by missions and the adapter |
| `features.py` / `models.py` | Prediction-time feature extraction; runtime heuristic and research model ladder |
| `evaluator.py` | Independent evaluation against hidden, hashed assets with an artifact allowlist |
| `episodes.py` / `abnormal.py` / `lifecycle.py` | Target construction, abnormal-event rules, phase tracking |
| `adapter.py` / `client.py` | External agent ingestion and its Python SDK |
| `benchmark.py` / `dataset.py` / `experiments.py` / `ablation.py` | Research collection, sufficiency gates, experiments |
| `storage.py` | SQLite schema, migrations and typed persistence helpers |

## Trust boundaries

1. **Agent workspace is untrusted.** Agent-written code runs only in a subprocess (scrubbed
   environment, timeouts) or a Docker container (no network, read-only root, all capabilities
   dropped, CPU/memory/PID limits). It never runs inside the API process.
2. **Evaluator is isolated.** Hidden tests live outside the workspace, are verified against
   `MANIFEST.json` hashes, and see only the task's allow-listed artifacts in a fresh directory.
3. **Prediction is separate from outcome.** Assessments only use events at or before the
   prediction step; targets are built afterwards from the evaluator result.
4. **Adapter input is observational.** It is schema-validated and can never invoke tools.
5. **Provenance is explicit.** `REAL_GROQ`, `DEMO`, `MOCK` and external sessions are stored
   separately; research experiments refuse anything that is not `REAL_GROQ`.
