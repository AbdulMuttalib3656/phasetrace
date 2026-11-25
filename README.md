# PHASETRACE

**A reliability layer for autonomous AI agents: observe every step, predict whether a struggling agent will recover or escalate, intervene, and verify the outcome independently.**

[![CI](https://github.com/AbdulMuttalib3656/phasetrace/actions/workflows/ci.yml/badge.svg)](https://github.com/AbdulMuttalib3656/phasetrace/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB)
![License](https://img.shields.io/badge/license-MIT-green)

![Mission trajectory](docs/screenshots/live-mission.png)
<sub>A mission on PYFIX-001: a real failing test triggers an escalation-risk assessment, the CHANGE_STRATEGY policy redirects the agent, and the repair is verified by hidden tests.</sub>

## The problem

Autonomous coding agents fail in a characteristic way: after an error they often enter
unproductive recovery loops, editing and re-running without converging, while still reporting
progress. Operators find out late, and the agent's own claim of success is not evidence.

PHASETRACE puts a control point around the agent:

1. **Observe**: every decision and tool call becomes a canonical trajectory event with a lifecycle phase (planning → execution → verification → recovery → completion).
2. **Assess**: when an abnormal event occurs (failing tests, tool errors, repeated failures), it estimates the probability of *escalation* using only information available at that moment.
3. **Intervene**: a configurable policy acts on it: `CONTINUE`, `CHANGE_STRATEGY` (redirect the agent), `ASK_USER` (pause for a human), or `STOP`.
4. **Verify**: after the run, a hidden, integrity-checked evaluator decides whether the task really succeeded. The agent never sees these tests.

Prediction and outcome are stored separately, so the platform can measure how good its own predictions are.

## Features

- **Live LLM agent**: Groq (default `openai/gpt-oss-120b`) using native function calling, a bounded context window, retry with `Retry-After` backoff, and fail-fast on provider errors.
- **Sandboxed execution**: agent-written code runs in a Docker container (no network, read-only root, all capabilities dropped, CPU/memory/PID limits) or, for development, a subprocess with a scrubbed environment and timeouts. It never runs inside the server process.
- **Independent evaluator**: hidden tests are verified against SHA-256 hashes and run on an allow-listed copy of the agent's artifacts, so `conftest.py` tricks or edited tests cannot fake success.
- **Human-in-the-loop**: real pause/resume. Your reply is passed to the agent as guidance and the same mission continues.
- **Mission control UI**: live trajectory with per-step tool output and rationale, risk meter, lifecycle, intervention controls, replay, prediction-vs-outcome comparison, JSON export.
- **External agent adapter**: any agent can stream events over HTTP or with the bundled Python SDK (`phasetrace.client`) and get back a prediction plus a recommended action.
- **Research pipeline**: a 15-task benchmark, leakage-audited features, task-grouped splits, a five-model ladder (M0–M4), ablations and grouped bootstrap confidence intervals. It runs only on real (`REAL_GROQ`) data and only once sufficiency gates pass.
- **Production basics**: API-key auth, rate and concurrency limits, security headers, restart recovery, health checks, non-root container, CI.

| Start a mission | Human-in-the-loop pause |
|---|---|
| ![Start](docs/screenshots/start-mission.png) | ![Ask user](docs/screenshots/ask-user.png) |
| **Prediction vs. independent outcome** | **Research gates on real data** |
| ![Result](docs/screenshots/result.png) | ![Research](docs/screenshots/research.png) |

## Architecture

```mermaid
flowchart LR
    UI[Web UI] --> API[FastAPI control plane]
    EXT[External agent / SDK] --> API
    API --> MS[MissionService]
    MS --> AR[AgentRunner]
    AR --> P[Groq · Reference agent]
    AR --> SB[Sandbox executor<br/>Docker · subprocess]
    AR --> LC[Lifecycle + abnormal events]
    LC --> RA[Reliability assessment]
    RA --> POL[Intervention policy]
    POL --> AR
    MS --> EV[Hidden independent evaluator]
    EV --> DB[(SQLite)]
    RA --> DB
    DB --> RS[Research pipeline]
```

Details: [docs/architecture/ARCHITECTURE.md](docs/architecture/ARCHITECTURE.md) ·
API: [docs/architecture/API_SPEC.md](docs/architecture/API_SPEC.md) (interactive at `/docs`) ·
Data model: [docs/architecture/DATA_MODEL.md](docs/architecture/DATA_MODEL.md)

## Quick start

Requirements: Python 3.11+. Docker is optional (needed for sandboxed live missions).

```bash
git clone https://github.com/AbdulMuttalib3656/phasetrace.git
cd phasetrace
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
phasetrace init
uvicorn phasetrace.api:app --reload
```

Open <http://127.0.0.1:8000> and click one of the three scenarios. They run a deterministic
**reference agent** through the real pipeline (real workspace, real failing tests, real
evaluator) and need no API key. Reference runs are labelled `DEMO` and never enter research data.

### Live missions with a real model

Create a `.env` file in the project root (never commit it):

```dotenv
GROQ_API_KEY=your-groq-key
PHASETRACE_EXECUTOR=docker        # run every tool call in a sandbox container
```

Start Docker, restart the server, choose **Live Groq agent** in the form, and start a mission.
The sandbox image is built automatically on first use. For quick local experiments without
Docker you can set `PHASETRACE_ALLOW_LOCAL_LIVE=1` instead (subprocess sandbox, development only).

### Connect your own agent

```python
from phasetrace.client import PhaseTraceClient

client = PhaseTraceClient("http://localhost:8000", api_key=None)
session = client.start_session("MY-TASK", policy="ASK_USER")
reply = session.event(step_index=3, phase="VERIFICATION", event_type="test_failure", success=False)
print(reply["prediction"]["probability_escalation"], reply["intervention_recommendation"])
session.complete("completed", evidence={"tests": "12 passed"})
```

A complete runnable example is in [`examples/external_agent.py`](examples/external_agent.py).

## Configuration

All settings are environment variables (a local `.env` file is loaded automatically).

| Variable | Default | Purpose |
|---|---|---|
| `PHASETRACE_API_KEY` | *(unset)* | When set, every data endpoint requires `Authorization: Bearer <key>`; the UI asks for it |
| `GROQ_API_KEY` | *(unset)* | Enables live missions |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model with tool-calling support |
| `PHASETRACE_EXECUTOR` | `local` | `docker` runs agent tools and evaluation in sandbox containers |
| `PHASETRACE_ALLOW_LOCAL_LIVE` | `0` | Allow live missions with the subprocess sandbox (development only) |
| `PHASETRACE_DATA_DIR` | `./data` | Database, workspaces and evaluation scratch space |
| `PHASETRACE_MAX_STEPS` | `40` | Agent step budget per mission |
| `PHASETRACE_MAX_CONCURRENT_MISSIONS` | `4` | Concurrent mission cap (HTTP 429 beyond it) |
| `PHASETRACE_MISSION_RATE_LIMIT` | `20` | Mission/session creations per client per minute (`0` disables) |
| `PHASETRACE_AGENT_HISTORY_STEPS` | `8` | Steps of history included in each model prompt |
| `PHASETRACE_MAX_TOKENS` | `2048` | Max output tokens per model call |
| `PHASETRACE_LOG_LEVEL` | `INFO` | Logging level |

Research thresholds (`PHASETRACE_MIN_TASK_GROUPS`, `PHASETRACE_MIN_RECOVERY_EPISODES`, …) are
documented in [`src/phasetrace/config.py`](src/phasetrace/config.py).

## Deployment

**Docker Compose** (reference runs and adapter):

```bash
docker compose up --build
```

**Live missions with Docker sandboxes** (Linux host; the server starts sibling sandbox
containers through the host daemon):

```bash
GROQ_API_KEY=... PHASETRACE_API_KEY=... docker compose --profile sandbox up --build phasetrace-sandbox
```

**Render**: [`render.yaml`](render.yaml) deploys the image with a persistent disk and a
generated API key. PaaS containers cannot start sandbox containers, so live missions stay
disabled there; use a VM with the sandbox profile to enable them.

The image runs as a non-root user, works with a read-only root filesystem, initialises its
database on start and exposes a health check at `/health`.

## Research workflow

```bash
phasetrace benchmark collect --provider groq --runs-per-task 3   # REAL_GROQ executions (Docker)
phasetrace data validate-data
phasetrace experiments run       # M0 → M4 with task-grouped splits
phasetrace experiments ablate
phasetrace experiments report
```

The **Research** page shows live progress against the sufficiency gates (task groups,
executions per task, recovery and escalation episodes) and the latest experiment's metrics.
Methodology: [docs/research/](docs/research/). Targets use a 12-step recovery horizon;
episodes that end before the horizon are right-censored rather than labelled.

### Measured results (REAL_GROQ, Docker sandbox, November 2026)

| Model | Runs | Tasks | Hidden-test success | Runs with ≥1 real failure | Failure episodes → recovered / escalated |
|---|---|---|---|---|---|
| `openai/gpt-oss-120b` | 36 | 12 | **35/36 (97.2%)** | 24/36 (67%) | 50 recovered / 0 escalated (2 censored) |
| `openai/gpt-oss-20b` | 16 | 9 | **15/16 (93.8%)** | 3/16 (19%) | 5 recovered / 3 escalated |

52 evaluated runs, 15 tasks, 498 logged agent steps, 45 abnormal events. Every outcome was
judged by the hidden evaluator (110 hidden tests passed, 3 failed). Runs that ended on a provider
rate limit are recorded as failed executions and excluded from the table.

**Finding:** the strong model recovered from every failure it hit, so the dataset has 55
recovery episodes but only 3 escalations, all from one task. The sufficiency gates therefore
keep the trained model ladder locked (escalation episodes 3/20, escalation task groups 1/5).
The pipeline refuses to report a classifier trained on one class, and it refuses to pool two
models into one training set.

The benchmark has 15 tasks across coding, data processing and API debugging. Ten are small
single-function repairs; five are harder: a defect spanning two modules (`MULTI-001`), a
non-terminating search (`ALGO-001`), a stateful cache (`STATE-001`), a validating parser
(`PARSE-002`) and pagination with validation (`API-003`).

## Testing

```bash
pip install -e . ruff
ruff check src tests examples
pytest
```

The suite (144 tests) covers the agent loop, sandbox isolation (secret scrubbing,
out-of-process execution, timeouts, shell-injection rejection), evaluator tamper resistance,
mission state machine and policies, API auth and limits, the adapter and SDK, frontend
contracts, and research integrity (leakage, provenance, grouped splits, target horizons).
CI runs lint, tests on Python 3.11/3.12 and a container smoke test on every push.

## Security model

- Agent code is untrusted and only runs in a sandbox, without server secrets in its environment.
- Docker sandboxes: `--network none`, `--read-only`, `--cap-drop ALL`, `no-new-privileges`, 1 CPU, 512 MB, 128 PIDs.
- The subprocess sandbox is a development convenience: it scrubs secrets and enforces timeouts but is not OS-level isolation.
- The evaluator is integrity-checked and isolated from the workspace; adapter input is validated and can never execute anything.
- Set `PHASETRACE_API_KEY` before exposing the server; responses include CSP, frame and content-type protections.

## Limitations

- The runtime predictor (`RUNTIME-HEURISTIC-1.0.0`) is a transparent, hand-weighted logistic
  score over prediction-time features. It is **not** a trained model. The trained model ladder
  stays locked until the escalation gates pass (see Measured results).
- Prediction quality is not causal evidence that an intervention changed an outcome.
- Missions bind to supported benchmark tasks; arbitrary free-form repositories are not executed.
- Mission threads live in one process; run a single server instance per database.

## Project structure

```text
src/phasetrace/   control plane, agent loop, providers, sandbox, evaluator, research engine, SDK
frontend/         mission-control web UI (vanilla JS, no build step)
benchmark/        task definitions, fixtures, hidden evaluator assets, reference repairs
configs/          versioned research configuration
docs/             architecture and research methodology
examples/         external agent integration example
tests/            unit, integration, security, e2e and research-integrity tests
```

## License

MIT. See [LICENSE](LICENSE).
