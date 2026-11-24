# Experiment Plan

1. Collect REAL_GROQ executions in Docker.
2. Run the immutable independent evaluator.
3. Freeze T0 using the abnormal-event taxonomy.
4. Construct prediction points after 1/3/5 subsequent observations.
5. Build three-state targets over the 12-step recovery horizon.
6. Validate provenance, target semantics, and trajectory integrity.
7. Build prediction-time features.
8. Fit phase-relative baselines from training-only pre-T0 source prefixes.
9. Run grouped task-level train/validation/test splitting.
10. Select thresholds on validation data only.
11. Evaluate M0-M4 on untouched test groups.
12. Persist grouped bootstrap uncertainty.
13. Run genuine ablations with the same validation threshold protocol.
14. Analyze calibration, lead time, false alarms, missed escalations, and failure cases.
15. Generate figures/report only from persisted real artifacts.

No experiment may use final evaluator outcomes or future trajectory information as prediction features.

## Product relationship
This experiment plan is a supporting research capability of the PHASETRACE reliability product. The product's live prediction and intervention flow does not manufacture research results; empirical conclusions still require the frozen REAL_GROQ/Docker protocol.
