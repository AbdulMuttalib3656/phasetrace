# PHASETRACE HTTP API

Interactive reference: `GET /docs` (Swagger UI) and `GET /openapi.json`.

## Authentication

When `PHASETRACE_API_KEY` is set, every `/api/v1/*` and legacy research endpoint requires
`Authorization: Bearer <key>` (or `X-API-Key: <key>`). `/health`, `/`, `/static/*` and `/docs`
stay public. Responses carry `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`
and a restrictive `Content-Security-Policy`.

## Errors

| Status | Meaning |
|---|---|
| 400 | Invalid request (unknown task, bad mode/policy, live mode unavailable) |
| 401 | Missing or wrong API key |
| 404 | Unknown mission, session or task |
| 409 | Not valid in the current state (restart a finished mission, approve when not awaiting input, delete a running mission) |
| 422 | Schema validation failed |
| 429 | Rate limit (`PHASETRACE_MISSION_RATE_LIMIT`) or concurrency limit (`PHASETRACE_MAX_CONCURRENT_MISSIONS`) reached |

## Health

`GET /health` returns versions, executor, `auth_required`, and `live: {available, reason, model}`.

## Tasks

| Method | Path | Description |
|---|---|---|
| GET | `/api/v1/tasks` | Supported benchmark task specifications |
| GET | `/api/v1/tasks/{task_id}` | One task |

## Missions

| Method | Path | Description |
|---|---|---|
| POST | `/api/v1/missions` | Create. Body: `task_id?`, `mission_text?`, `mode` (`demo`\|`live`), `policy` (`CONTINUE`\|`CHANGE_STRATEGY`\|`ASK_USER`\|`STOP`), `confidence_threshold` (0–1) |
| GET | `/api/v1/missions?limit&offset&status` | Paginated list, newest first |
| GET | `/api/v1/missions/{id}` | Full detail: mission, config, task, events, runtime predictions, episodes, evaluations, interventions |
| POST | `/api/v1/missions/{id}/start` | Start a created mission (409 if already finished) |
| POST | `/api/v1/missions/{id}/intervene` | Body `{action, approved, user_input?}` — see below |
| POST | `/api/v1/missions/{id}/pause` | Shortcut for `ASK_USER` with `approved=false` |
| POST | `/api/v1/missions/{id}/continue` | Shortcut for `CONTINUE` |
| POST | `/api/v1/missions/{id}/stop` | Stop; the mission is still independently evaluated |
| GET | `/api/v1/missions/{id}/export` | JSON download of the full evidence record |
| DELETE | `/api/v1/missions/{id}` | Delete a finished mission and its records (204) |
| GET | `/api/v1/missions/{id}/events` · `/trajectory` · `/analysis` · `/evaluation` | Subsets of the detail |

Mission statuses: `created → running ⇄ awaiting_user → completed | failed | stopped`;
`interrupted` marks missions that were active when the server restarted.

Intervention semantics while a mission runs:

* `ASK_USER, approved=false` — pause at the next step and wait for the operator.
* `ASK_USER, approved=true, user_input` — resume a paused mission; the text is passed to the agent as guidance.
* `CONTINUE` / `CHANGE_STRATEGY` — resume if paused, otherwise inject guidance into the next decision.
* `STOP` — end the mission.

## External agent adapter

| Method | Path | Body |
|---|---|---|
| POST | `/api/v1/adapter/sessions` | `{task_id, metadata: {policy?, confidence_threshold?, ...}}` |
| POST | `/api/v1/adapter/events` | `{session_id, event: {step_index ≥ 0, phase, event_type, success?, tool_name?, agent_action?, error_code?, observation?, execution_latency_ms?}}` |
| POST | `/api/v1/adapter/sessions/{id}/complete` | `{execution_status: completed\|failed\|stopped\|paused\|awaiting_user, evidence: {...non-empty}}` |

An abnormal event (`test_failure`, `tool_error`, `verification_failure`, `invalid_action`,
`unexpected_environment`, or `success: false`) returns `prediction`, `evidence` and
`intervention_recommendation`: the session policy when escalation is predicted, otherwise
`CONTINUE`. Completion evidence is stored as client-reported metadata and is never treated as
an independent evaluation. Events after a terminal status return 409.

A Python client is included: `phasetrace.client.PhaseTraceClient`.

## Reliability and research

| Method | Path | Description |
|---|---|---|
| GET | `/api/v1/reliability/summary` | Counts by status/mode, evaluation success, episode targets, prediction agreement and Brier score |
| GET | `/api/v1/failures` | Predictions that disagree with evaluator-confirmed targets |
| GET | `/api/v1/research/status` | REAL_GROQ dataset counts, sufficiency gates and the latest experiment's metrics |
| GET | `/api/v1/experiments` | Experiment manifests |

Legacy read-only research endpoints: `/tasks`, `/runs`, `/runs/{id}`, `/episodes`,
`/episodes/{id}`, `/experiments`, `/metrics`, `/failures`.
