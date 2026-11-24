# Target Definition — Version 3.1.0

This version is frozen for the release.

## Prediction structure

- **T0:** first event matching the versioned abnormal-event taxonomy.
- **Tp:** a prediction timestamp after T0, by default after 1, 3, or 5 subsequent trajectory steps when available and within the horizon.
- **Observation window:** `(T0, Tp]`.
- **Recovery horizon:** 12 subsequent valid trajectory steps by default (`PHASETRACE_RECOVERY_HORIZON`).

The horizon is a target-definition boundary, not a source of prediction features.

## Target states

### RECOVERY

Both conditions are required:

1. qualifying restoration evidence occurs inside `(T0, T0 + H]`; and
2. the independent evaluator confirms task success.

### ESCALATION

All conditions are required:

1. the horizon is actually reached;
2. no qualifying restoration evidence occurs inside the horizon; and
3. the independent evaluator confirms failure/timeout under the frozen task evaluator.

### UNRESOLVED / CENSORED

If neither confirmed condition can be established, the episode remains `UNRESOLVED` and is right-censored. It is not silently converted to failure.

## Independence

The predictor never consumes evaluator output, future trajectory events, future test results, final completion state, or hidden evaluator assets. The evaluator runs separately from the predictor and uses immutable task-specific evaluator assets.

## Episode schema

Each episode stores:

- `episode_id`
- `mission_id` / `run_id`
- `task_id`
- `abnormal_event_timestamp`
- `prediction_timestamp`
- `observation_window_start`
- `observation_window_end`
- `horizon_steps`
- `mission_max_steps`
- `target`
- `target_status`
- `target_confidence`
- `target_evaluation_id`
- `target_definition_version`
- `phase`
- `feature_version`
- `dataset_version`
- `data_provenance`

No target semantics are inferred from the model prediction.

## Product boundary
Completed product missions display the target-derived independent outcome separately from the prediction made at `Tp`. The UI must not backfill a prediction from the known final outcome.
