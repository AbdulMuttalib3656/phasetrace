# PHASETRACE API Specification

## Health
`GET /health`

## Product tasks
`GET /api/v1/tasks`
`GET /api/v1/tasks/{task_id}`

## Missions
`GET /api/v1/missions`
`POST /api/v1/missions`
`GET /api/v1/missions/{mission_id}`
`POST /api/v1/missions/{mission_id}/start`
`POST /api/v1/missions/{mission_id}/pause`
`POST /api/v1/missions/{mission_id}/continue`
`POST /api/v1/missions/{mission_id}/intervene`
`POST /api/v1/missions/{mission_id}/stop`
`GET /api/v1/missions/{mission_id}/events`
`GET /api/v1/missions/{mission_id}/trajectory`
`GET /api/v1/missions/{mission_id}/analysis`
`GET /api/v1/missions/{mission_id}/evaluation`

## Adapter
`POST /api/v1/adapter/sessions`
`POST /api/v1/adapter/events`
`POST /api/v1/adapter/sessions/{session_id}/complete` — requires JSON `{ "execution_status": "completed|failed|stopped|paused|awaiting_user", "evidence": { ... } }`. Status must be in the supported set, evidence must be non-empty, and at least one trajectory event must already exist. Client evidence is stored as external-reported metadata; it is not treated as an independent evaluator result.

## Reliability / research
`GET /api/v1/reliability/summary`
`GET /api/v1/failures`
`GET /api/v1/experiments`

All request bodies are validated. Adapter events are observational and cannot execute commands. The adapter is a control-plane integration boundary, not a remote execution agent. When `PHASETRACE_API_KEY` is configured in the environment, the adapter endpoints enforce `Authorization: Bearer <key>` or `X-API-Key: <key>` header validation; if unset, endpoints operate in open local mode. Public deployments should be hosted behind a trusted authenticated boundary.
