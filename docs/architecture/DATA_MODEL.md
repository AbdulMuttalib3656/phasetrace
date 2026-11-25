# PHASETRACE Data Model

SQLite (WAL mode). Every per-mission table is keyed by `mission_id`.

| Table | Purpose |
|---|---|
| `missions` | User-visible missions and adapter sessions: task, status, mode, policy, configuration snapshot (including any error) |
| `trajectory_events` | Canonical event stream: step index, lifecycle phase, event type, tool, success, latency, observation, rationale |
| `runtime_predictions` | Assessments at prediction steps: probability, threshold, model/feature version, feature snapshot, evidence signals |
| `interventions` | Policy and operator actions with status (`applied`, `pending`, `recommended`) and reason |
| `evaluations` | Independent evaluator results with hidden-test pass/fail counts |
| `abnormal_events` | Abnormal events detected after a run, with the matching rule |
| `episodes` | Recovery windows: abnormal step, prediction step, horizon, target (`recovery`/`escalation`/`unresolved`), provenance |
| `predictions` | Predictions linked to episodes (runtime or experiment) |
| `benchmark_runs` | Execution provenance: provider, model, executor, versions, timestamps |
| `features`, `experiments`, `metrics` | Research pipeline outputs |
| `tasks` | Registered benchmark task specifications |

Schema migrations are declarative (`storage._MIGRATIONS`) and applied on start-up.
