# PHASETRACE
## AI Agent Reliability & Recovery Platform

**Observe. Verify. Recover.**

PHASETRACE is a reliability layer for autonomous agents. It captures execution events, derives lifecycle context, detects abnormal behavior, assesses recovery versus escalation from information available at the prediction point, applies a visible intervention policy, and independently verifies the final result. Runtime prediction uses the shared PHASETRACE feature representation through a versioned product estimator; it is not a fabricated fixed probability and is not presented as an empirical research result.

It is a **working product first**. The research benchmark and integrity pipeline remain available underneath it for reproducible evaluation; no empirical research result is bundled or fabricated.

## 1. What it is

PHASETRACE provides a mission-control environment for an agent working inside an isolated task workspace. A built-in agent can execute a real repair task, while a generic HTTP adapter lets external agents emit the same canonical trajectory events.

## 2. Why it exists

Autonomous agents can enter unproductive recovery loops after errors. PHASETRACE makes the trajectory visible, separates prediction from independent verification, and turns reliability assessment into a configurable, auditable control point.

## 3. 60-second demo

```bash
python -m phasetrace init
uvicorn phasetrace.api:app --reload
```

Open `http://127.0.0.1:8000`. Select one of the supported task specifications and start a controlled reference run, or choose one of the three task shortcuts. The reference runner uses the real workspace/tool/evaluator pipeline but deterministic behavior; it is labelled DEMO and never enters REAL_GROQ research evidence.

## 4. Architecture

```text
UI → API / Control Plane → Mission Manager
                         → Built-in Agent / Generic Adapter
                         → Sandbox → Trajectory
                         → Lifecycle + Abnormal Event Engine
                         → Reliability Assessment
                         → Intervention Policy
                         → Immutable Evaluator
                         → Storage → UI
```

The evaluator is a separate trust boundary. It receives only explicitly allowlisted task artifacts and never receives arbitrary agent-created configuration or hidden assets.

## 5. Live mission flow

`START → PLAN → EXECUTE → ABNORMAL EVENT → PREDICTION → POLICY → RECOVERY/USER INPUT → VERIFY → RESULT`

Every primary UI action maps to a backend capability. There are no prerecorded mission events presented as live execution.

## 6. Recovery / escalation

The product distinguishes **PHASETRACE PREDICTION** from **INDEPENDENT VERIFICATION**. Prediction uses only information available at the prediction timestamp. Final outcome construction remains evaluator-driven and preserves unresolved/censored cases where the recovery horizon is not satisfied.

## 7. Built-in agent

The live provider is Groq through a provider abstraction and the built-in product path uses the shared AgentRunner decision interface. Demo mode uses a deterministic tool-driven runtime for reproducible local demonstrations. Both operate through task workspaces and the existing tool policy. Groq credentials are read only from environment configuration and are never rendered back to the browser.

## 8. Agent adapter

External agents can create a session, emit canonical events, receive a prediction/evidence/intervention response for abnormal events, and submit explicit execution status plus non-empty client-reported evidence to close the session. A client completion report is not an independent evaluator result:

```text
POST /api/v1/adapter/sessions
POST /api/v1/adapter/events
POST /api/v1/adapter/sessions/{session_id}/complete
```

The adapter accepts validated event data only; adapter input is observational and cannot execute commands. Completion without a valid status, evidence, and at least one recorded trajectory event is rejected. The adapter does not authenticate arbitrary external clients in this build; deploy behind an authenticated trusted boundary before exposing it publicly. See `docs/architecture/API_SPEC.md`.

## 9. Runtime prediction and evidence

Runtime predictions record the prediction timestamp, horizon, model/feature version, feature snapshot, and evidence signals. The predictor only consumes trajectory information available at that timestamp. It uses the same PHASETRACE feature representation as the research model ladder, with a versioned product estimator when no trained REAL_GROQ model artifact is available. It is not presented as an empirical research result.

## 10. Intervention policies

PHASETRACE supports:

- `CONTINUE`
- `CHANGE_STRATEGY`
- `ASK_USER`
- `STOP`

Policy decisions are visible and logged. `CHANGE_STRATEGY` passes intervention context into subsequent built-in-agent decisions. `ASK_USER` is a genuine waiting state and resumes the same mission. `STOP` terminates the mission without rewriting it as successful completion.

## 11. Independent evaluator

Hidden evaluator assets are integrity-hashed and remain outside the agent workspace. Evaluation receives only `TaskSpec.expected_artifacts` (or the explicit visible-artifact fallback). Arbitrary agent files such as `conftest.py`, pytest configuration, import hooks, and extra modules are excluded. Prediction and evaluator outputs are stored separately.

## 12. UI

The browser UI uses a warm editorial visual system: cream and sage surfaces, dark ink typography, restrained terracotta accents, serif headlines, compact monospaced evidence, and a local landscape SVG. It includes mission selection, three controlled task shortcuts, live trajectory, reliability analysis, interventions, result comparison, replay, research notes, and the external-agent integration guide. Layouts adapt for tablet/mobile, and keyboard focus/reduced-motion preferences are supported.

The mission selector only launches supported task specifications. Arbitrary free-form mission execution is not yet implemented, and the UI says so rather than implying a free-form prompt is being executed.

## 13. Quick start

Prerequisites: Python 3.11+, Docker Desktop for isolated live execution, and a browser.

```bash
python -m venv .venv
# activate the environment
pip install -e .
python -m phasetrace init
uvicorn phasetrace.api:app --reload
```

Copy `.env.example` to `.env` for local configuration. Do not commit `.env`.

## 14. Live Groq setup

Set `GROQ_API_KEY` and optionally `GROQ_MODEL`. Select LIVE/Groq execution only when the key and Docker runtime are available. Real research collection continues to require the existing REAL_GROQ gates.

## 15. Demo mode

Demo mode is explicitly labelled `DEMO`. It runs a fresh benchmark fixture, produces an actual failing test event, changes strategy, repairs the allowlisted artifact, runs tests again, and invokes the independent evaluator. Demo telemetry is not research evidence.

## 16. External agent integration

Create an adapter session, emit events using the canonical schema, then complete the session. The adapter documentation and example payload are available in the UI and API specification.

## 17. Research / evaluation capabilities

The existing benchmark pipeline remains available under `benchmark/`, `src/phasetrace/benchmark.py`, `src/phasetrace/experiments.py`, and `docs/research/`. It retains REAL_GROQ gating, prediction-time leakage controls, task-level grouped splits, target definition 3.1.0, feature version 2.3.0, recovery horizon 12, prediction offsets 1/3/5, and grouped bootstrap where sufficient groups exist.

The current controlled benchmark contains **10 task groups**. It is not presented as large-scale, and research conclusions depend on independent real executions and task diversity.

## 18. Security

Execution uses the existing workspace restrictions, Docker resource controls where Docker is selected, command policy, path validation, secret isolation, evaluator isolation, and release-integrity checks. These controls are not claimed to be a formal security guarantee.

## 19. Testing

Run:

```bash
pytest -q
```

Product, integration, frontend, evaluator, security, research-integrity, adapter, and release tests are included. The release validation report is updated from the final observed run. The delivered archive should be extracted and tested as a separate release check; results are recorded only after that check actually completes.

## 20. Limitations

PHASETRACE does not guarantee recovery or failure prediction. Runtime reliability assessment is not causal proof. External framework integrations are not claimed unless implemented through the documented adapter. Live Groq and Docker validation are environment-dependent.

## 21. Project structure

```text
src/phasetrace/        product, control plane, agent, evaluator, research engine
frontend/              mission-control web UI
benchmark/             task definitions, fixtures, immutable evaluator assets
docs/                  product, architecture, engineering, project, research
configs/               runtime and experiment configuration
tests/                 unit, integration, security, e2e, research-integrity
scripts/               smoke, research, release tooling
```

See `docs/project/WHAT_YOU_NEED_TO_CHANGE.md` for the shortest setup path.
