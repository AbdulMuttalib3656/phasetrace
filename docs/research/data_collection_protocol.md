# PHASETRACE Real-Data Collection Protocol v1.0.0

This is the authoritative protocol for collecting the real benchmark dataset. A collection batch is compatible only when its protocol, benchmark, target, feature, provider/model, task versions, and runtime configuration agree.

## Frozen configuration

- Benchmark version: `1.0.0`
- Task suite: versioned task definitions under `benchmark/tasks/definitions/`
- Current controlled task groups: 10
- Provider: `Groq`
- Execution provenance: `REAL_GROQ`
- Executor: Docker, image `phasetrace-task:1.0`
- Lifecycle: deterministic derived lifecycle engine, version `1.0.0`
- Abnormal-event taxonomy: `1.0.0`
- Target definition: `3.1.0`
- Feature version: `2.3.0`
- Recovery horizon: 12 subsequent steps
- Prediction offsets: 1, 3, and 5 subsequent steps when available
- Default research collection: 3 executions per task; override explicitly with the collection CLI
- Temperature: configured through `PHASETRACE_TEMPERATURE`
- Max output tokens: configured through `PHASETRACE_MAX_TOKENS`
- Execution timeout: configured through `PHASETRACE_TIMEOUT_SECONDS` and task limits
- Random seed: `PHASETRACE_SEED`
- Grouping: `task_id`; all episodes from the same task remain in one group and all episodes from a task execution remain together
- Collection controls: `--runs-per-task` means executions per selected task; `--runs` is valid only when exactly one task is selected
- Bootstrap: grouped bootstrap, configurable by `PHASETRACE_BOOTSTRAP_ITERATIONS`

## Agent protocol

The benchmark agent receives the versioned task description, allowed tools, visible fixture, and task success criteria. It does not receive hidden evaluator assets, evaluator configuration, target labels, or future evaluator results. The evaluator receives only explicitly allowlisted task artifacts from the agent workspace, using `expected_artifacts` (falling back to `visible_artifacts` only when no expected-artifact allowlist exists). Arbitrary agent-created files and evaluation configuration are excluded. The hidden evaluator assets remain outside the agent workspace and read-only. This is an artifact allowlist boundary, not a claim of stronger isolation than the execution environment provides.

The system prompt is versioned by the benchmark implementation. Changes to it require a new collection protocol/dataset version.

## Prediction timing

`T0` is the first event matching the frozen abnormal-event taxonomy. A prediction is made only at a configured subsequent trajectory point. Features must be computable from observations available at that prediction timestamp.

## Target and censoring

The target uses the frozen recovery horizon. `RECOVERY` requires restoration evidence inside the horizon plus independent evaluator confirmation. `ESCALATION` requires the horizon to be reached plus independent evaluator-confirmed failure. Otherwise the episode is `UNRESOLVED`/censored.

## Exclusion criteria

Runs are excluded from research inference when they have invalid provenance, malformed trajectories, missing independent evaluation, target-definition mismatch, feature-version mismatch, incompatible collection configuration, split contamination, or leakage. Exclusion reasons are persisted in the dataset manifest.

## Provenance

Only `REAL_GROQ` runs are eligible for final research experiments. `MOCK`, `SYNTHETIC`, and `DEMO` data are testing/development data only and cannot silently enter research results.

## Dataset manifest

Each collection batch updates `data/manifests/dataset_manifest.json` with counts, task versions, provider/model, configuration, collection timestamps, provenance, exclusions, and experiment-relevant versions. Critical configuration changes require a new dataset version.

## Reproduction

Use `scripts/run_research_pipeline.sh` for the real collection/analysis path. Use `scripts/run_mock_smoke.sh` only for software validation; it cannot produce research evidence.

## Product boundary
The product UI may run DEMO missions for reproducible local demonstration. DEMO/MOCK telemetry is never eligible for final research inference. The frozen real-data protocol applies only to empirical research collection.
