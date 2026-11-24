# Research Methodology

PHASETRACE evaluates an empirical prediction question rather than a causal claim.

## Experimental unit

A modeling episode is a prediction point after the first predefined abnormal event in one agent execution. Multiple episodes from one execution remain grouped with that execution/task group during splitting and uncertainty estimation.

## Benchmark

The release contains 10 controlled task definitions across coding/debugging, API, and data/tool-use families. These are benchmark specifications, not evidence of a large corpus. Final inference depends on the number and diversity of independent REAL_GROQ executions collected.

## Agent and evaluator

Real benchmark executions use a Groq-backed LLM agent inside Docker. Agent-visible tests are not the final oracle. Task-specific hidden evaluator assets are frozen under `benchmark/evaluator/`, hashed, and mounted separately. The evaluator receives only explicitly allowlisted task artifacts from the agent workspace; arbitrary agent-created files and evaluation configuration are excluded. Hidden evaluator assets remain outside the agent workspace and read-only.

## Target

Target definition 3.1.0 uses T0, a fixed recovery horizon, RECOVERY, ESCALATION, and UNRESOLVED/CENSORED states. Recovery requires restoration evidence plus independent evaluator success. Escalation requires horizon completion, no qualifying restoration evidence, and evaluator-confirmed failure.

## Temporal integrity

All features are prediction-time bounded. Recovery-dynamics features use only `(T0, Tp]`. Phase-relative baselines use training-only pre-abnormal source-run prefixes. Independent wall-clock timestamps are not used to exclude training observations.

## Splits

The default grouping unit is task ID, keeping all executions and episodes for a task together. This is deliberately conservative because repeated executions of the same task can share structure.

## Model ladder

M0 through M4 add information incrementally from trajectory position through generic behavior, lifecycle identity, phase-relative behavior, and post-event recovery dynamics. Logistic regression is the initial interpretable model family.

## Thresholds and uncertainty

Thresholds are selected only on validation data using F1. The test set is evaluated once. AUROC, AUPRC, F1, and Brier receive grouped bootstrap uncertainty when at least three independent task groups and sufficient valid bootstrap replicates exist. Otherwise the interval is reported as unavailable.

## Ablations

A1, A2, A3, A4, A6, and A7 are implemented. A5 is not applicable because no controller-proximal features are present in the primary design; it is not represented as a no-op result.

## Research integrity gate

Final research reports require REAL_GROQ provenance, valid confirmed binary labels, sufficient independent task groups, a clean data validation audit, and no leakage. No synthetic or mock result is eligible for final inference.

## Lifecycle semantics and system role

PHASETRACE lifecycle phases are **derived lifecycle states** generated deterministically from observed trajectory events by the versioned lifecycle engine. They are not hidden ground-truth labels and do not represent inaccessible real-world agent state.

PHASETRACE does not control the benchmark agent's recovery behavior in the current experiment. The benchmark agent generates the trajectory; PHASETRACE derives lifecycle state, detects predefined abnormal events, constructs prediction episodes, predicts recovery/escalation, and analyzes the independent evaluator outcome. The study is predictive and does not establish a causal effect of lifecycle conditioning.

## Product relationship
The methodology supports the reliability platform but does not define the only user experience. The browser product can run a mission in DEMO or LIVE mode; DEMO executions are explicitly non-research provenance.
