# Feature Leakage Audit — Feature Version 2.3.0

Every feature must be knowable at the exact prediction timestamp `Tp`.

| Group | Examples | Availability |
|---|---|---|
| Generic behavior | tool counts, error rate, latency, repair attempts | events at or before `Tp` |
| Lifecycle | phase, position fraction, phase duration | lifecycle state at `Tp`; no future transitions |
| Phase-relative | latency z/deviation | training-only source-run pre-abnormal prefixes |
| Recovery dynamics | error/success trend, repair activity, stabilization | only `T0 < t <= Tp` |

## Position fraction

`position_fraction = prediction_step / mission_max_steps`, capped to `[0,1]`. `mission_max_steps` is predeclared in configuration and does not depend on future trajectory length.

## Phase duration

`phase_time_steps = prediction_step - latest_visible_entry_step_of_current_phase`.

The entry is derived only from the visible prefix. Repeated visits to a phase use the latest visible entry. Future phase transitions cannot change the value.

## Phase-relative baseline

PHASETRACE uses the pre-event baseline strategy. For each prediction episode, only training-split observations from the appropriate phase and **strictly before each source execution's own T0** are eligible. Independent executions are not compared by wall-clock timestamp because their clocks are not a shared research time axis.

For every baseline source the metadata records:

- source run
- maximum eligible source step
- source T0 step
- source timestamps for audit only
- baseline split
- baseline scope
- temporal boundary rule
- baseline sample count

No validation/test observations, source-run post-T0 observations, evaluator outcomes, or target labels are baseline inputs.

## Automated rejection rules

The experiment is blocked if any feature has:

- future/target-derived semantics;
- source events after `Tp`;
- a non-training baseline;
- a source-run baseline observation at/after its T0;
- declared future dependency;
- controller-proximal metadata in the primary feature set;
- inconsistent availability metadata.

The test suite includes future-observation invariance tests: two trajectories identical through `Tp` must produce identical prediction-time features even when their futures differ.

## Product runtime
The same prediction-time rule applies to live mission assessment: the reliability layer must not consume final evaluator status or future trajectory events while producing a prediction.
