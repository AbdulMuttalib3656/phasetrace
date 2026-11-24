# PHASETRACE Data Model

Core product entities:

- `Mission`: user-visible execution and state.
- `MissionConfiguration`: serialized runtime policy/configuration snapshot.
- `AgentSession`: built-in or adapter execution context.
- `TrajectoryEvent`: canonical event with mission/session identity and provenance fields.
- `LifecycleState`: derived lifecycle phase at an event.
- `AbnormalEvent`: detected abnormal trajectory event.
- `RecoveryEpisode`: prediction window and target semantics.
- `Prediction`: prediction-time assessment, separate from outcome.
- `Intervention`: policy action and approval state.
- `Evaluation`: independent final verification.
- `TaskSpec`: task, tools, artifact allowlist and evaluator definition.
- `AdapterSession`: external-agent ingestion session.
- `ExperimentRun`: research-only experiment metadata.

Research tables remain backward compatible. Product tables use mission IDs as the primary join key.
