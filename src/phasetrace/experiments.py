from __future__ import annotations

import json
import uuid
from dataclasses import asdict

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from .abnormal import detect_abnormal
from .config import SOFTWARE_VERSION, experiment_group_key, settings
from .dataset import check_configuration_consistency, check_sufficiency, write_manifest
from .features import FEATURE_VERSION, extract_features, phase_baseline
from .leakage import audit_baseline_metadata, audit_features, audit_splits
from .models import (
    evaluate_binary,
    expected_calibration_error,
    fit_model,
    grouped_split,
    make_X,
    select_threshold,
)
from .schemas import Episode, TrajectoryEvent
from .statistics import grouped_bootstrap_metric

REAL = {"REAL_GROQ"}
LABELED = {"recovery", "escalation"}


def _events(store, mission):
    out = []
    for x in store.query(
        "SELECT * FROM trajectory_events WHERE mission_id=? ORDER BY step_index", (mission,)
    ):
        out.append(
            TrajectoryEvent(
                mission_id=x["mission_id"],
                task_id=x["task_id"],
                timestamp=x["timestamp"],
                step_index=x["step_index"],
                phase=x["phase"],
                event_type=x["event_type"],
                agent_action=x["agent_action"],
                tool_name=x["tool_name"],
                execution_latency_ms=x["execution_latency_ms"],
                success=None if x["success"] is None else bool(x["success"]),
                error_code=x["error_code"],
                observation=x["observation"],
                evidence_changes=json.loads(x["evidence_changes"] or "{}"),
                state_context=json.loads(x["state_context"] or "{}"),
            )
        )
    return out


def _baseline_events_for_prediction(rows, train_idx, episode_row):
    baseline = []
    for i in train_idx:
        source = rows[int(i)]
        source_events = sorted(source["events"], key=lambda e: (e.step_index, e.timestamp))
        abnormalities = detect_abnormal(source_events)
        source_t0 = min((e.step_index for e in abnormalities), default=None)
        for e in source_events:
            if e.phase != episode_row.phase or e.execution_latency_ms is None:
                continue
            if source_t0 is not None and e.step_index >= source_t0:
                continue
            baseline.append(e)
    return baseline


def _baseline_bounds(rows, train_idx, episode_row):
    bounds = []
    for i in train_idx:
        source = rows[int(i)]
        events = sorted(source["events"], key=lambda e: (e.step_index, e.timestamp))
        abnormalities = detect_abnormal(events)
        t0 = min((e.step_index for e in abnormalities), default=None)
        eligible = [
            e
            for e in events
            if e.phase == episode_row.phase
            and e.execution_latency_ms is not None
            and (t0 is None or e.step_index < t0)
        ]
        if eligible:
            bounds.append(
                {
                    "mission_id": source["mission_id"],
                    "max_step": max(e.step_index for e in eligible),
                    "source_t0_step": t0,
                    "max_timestamp": max(e.timestamp for e in eligible).isoformat()
                    if eligible
                    else None,
                    "source_t0_timestamp": next(
                        (e.timestamp.isoformat() for e in events if e.step_index == t0), None
                    )
                    if t0 is not None
                    else None,
                }
            )
    return bounds


def _feature_metadata(ep, run, baseline_meta):
    return {
        "availability_step": ep.prediction_step,
        "prediction_timestamp": ep.prediction_timestamp.isoformat()
        if ep.prediction_timestamp
        else None,
        "max_source_step": ep.prediction_step,
        "target_derived": False,
        "controller_proximal": False,
        "data_provenance": run["data_provenance"],
        "provider": run["provider"],
        "provider_model": run["provider_model"],
        "benchmark_version": run["benchmark_version"],
        "feature_version": FEATURE_VERSION,
        "sufficiency": baseline_meta.get("sufficiency", {}),
        "baseline_split": baseline_meta.get("baseline_split", "none"),
        "baseline_scope": baseline_meta.get("baseline_scope", "none"),
        "baseline_source_runs": baseline_meta.get("baseline_source_runs", []),
        "baseline_source_bounds": baseline_meta.get("baseline_source_bounds", []),
        "baseline_time_boundary": baseline_meta.get(
            "baseline_time_boundary", "source_run_T0_exclusive"
        ),
        "baseline_n": baseline_meta.get("baseline_n", 0),
        "baseline_future_dependency": False,
    }


def build_rows(store, persist=True, eligible_only=False):
    eps = store.query(
        "SELECT e.*, b.data_provenance,b.provider,b.provider_model,b.benchmark_version FROM episodes e JOIN benchmark_runs b ON e.mission_id=b.mission_id ORDER BY e.mission_id,e.prediction_step"
    )
    rows = []
    for e in eps:
        ep = Episode(**e)
        events = _events(store, ep.mission_id)
        run = {
            "data_provenance": e["data_provenance"],
            "provider": e["provider"],
            "provider_model": e["provider_model"],
            "benchmark_version": e["benchmark_version"],
        }
        vals = extract_features(events, ep, baseline_events=None)
        meta = _feature_metadata(ep, run, {})
        if persist:
            store.add_features(ep.episode_id, FEATURE_VERSION, vals, meta)
        task = store.query("SELECT task_family FROM tasks WHERE task_id=?", (ep.task_id,))
        rows.append(
            {
                "episode_id": ep.episode_id,
                "values": vals,
                "target": ep.target,
                "task_id": ep.task_id,
                "group": ep.task_id,
                "task_family": task[0]["task_family"] if task else "unknown",
                "data_provenance": e["data_provenance"],
                "mission_id": ep.mission_id,
                "events": events,
                "prediction_step": ep.prediction_step,
                "prediction_timestamp": ep.prediction_timestamp,
                "episode": ep,
                "feature_metadata": meta,
            }
        )
    if eligible_only:
        rows = [r for r in rows if r["target"] in LABELED]
    return rows


def _recompute_training_baselines(rows, train_idx, store):
    for r in rows:
        ep = r["episode"]
        baseline_events = _baseline_events_for_prediction(rows, train_idx, ep)
        bounds = _baseline_bounds(rows, train_idx, ep)
        bm = phase_baseline(baseline_events, ep.phase, ep.prediction_timestamp, ep.prediction_step)
        vals = extract_features(r["events"], ep, baseline_events=baseline_events, baseline_meta=bm)
        source_runs = sorted({e.mission_id for e in baseline_events})
        run = store.query(
            "SELECT provider,data_provenance,provider_model,benchmark_version FROM benchmark_runs WHERE mission_id=?",
            (ep.mission_id,),
        )[0]
        meta = _feature_metadata(
            ep,
            run,
            {
                "baseline_split": "train",
                "baseline_scope": "training_pre_abnormal_historical_prefix",
                "baseline_time_boundary": "source_run_T0_exclusive",
                "baseline_n": bm["n"],
                "baseline_source_runs": source_runs,
                "baseline_source_bounds": bounds,
            },
        )
        r["values"] = vals
        r["feature_metadata"] = meta
        store.add_features(ep.episode_id, FEATURE_VERSION, vals, meta)
    issues = audit_baseline_metadata(rows)
    if issues:
        raise RuntimeError(
            f"Research result unavailable: temporally invalid phase baseline: {issues[0]}"
        )


def _check_research_ready(rows, store=None):
    if store is not None:
        runs = store.query("SELECT DISTINCT data_provenance FROM benchmark_runs")
        if any(r["data_provenance"] != "REAL_GROQ" for r in runs):
            raise RuntimeError(
                "Research result unavailable: final experiments accept REAL_GROQ episodes only; mock/synthetic/demo contamination detected."
            )
    if not rows:
        raise RuntimeError("Research result unavailable: no labeled episodes exist.")
    if any(r["data_provenance"] != "REAL_GROQ" for r in rows):
        raise RuntimeError(
            "Research result unavailable: final experiments accept REAL_GROQ episodes only; mock/synthetic/demo contamination detected."
        )
    if (
        store is not None
        and len({r[experiment_group_key()] for r in rows}) < settings.min_task_groups
    ):
        raise RuntimeError(
            f"Research result unavailable: minimum independent task groups required is {settings.min_task_groups}."
        )
    if len({r["target"] for r in rows}) < 2:
        raise RuntimeError(
            "Research result unavailable: both recovery and escalation labels are required."
        )


def _persist_metric(store, exp_id, model_id, name, value, metadata):
    if value is None or not np.isfinite(value):
        return
    with store.connect() as c:
        c.execute(
            "INSERT INTO metrics VALUES (?,?,?,?,?)",
            (exp_id, model_id, name, float(value), json.dumps(metadata)),
        )


def run_experiment(store):
    rows = build_rows(store, True, eligible_only=True)
    _check_research_ready(rows, store)
    config_issues = check_configuration_consistency(store)
    if config_issues:
        raise RuntimeError(
            "Research result unavailable: incompatible collection configurations: "
            + "; ".join(config_issues)
        )
    tr, va, te = grouped_split(rows, seed=settings.seed, group_key=experiment_group_key())
    split = {"train": tr, "validation": va, "test": te}
    if audit_splits(rows, split):
        raise RuntimeError("Research result unavailable: grouped split leakage detected.")
    test_groups = len({rows[int(i)][experiment_group_key()] for i in te})
    suff = check_sufficiency(store, test_groups=test_groups)
    if not suff.eligible:
        raise RuntimeError(
            "Research result unavailable: dataset sufficiency gate failed: "
            + "; ".join(suff.reasons)
        )
    _recompute_training_baselines(rows, tr, store)
    if audit_features(store):
        raise RuntimeError("Research result unavailable: feature leakage audit failed.")
    if audit_baseline_metadata(rows):
        raise RuntimeError("Research result unavailable: phase-relative baseline leakage detected.")
    exp_id = str(uuid.uuid4())
    manifest = {
        "software_version": SOFTWARE_VERSION,
        "experiment_id": exp_id,
        "dataset_version": settings.dataset_version,
        "benchmark_version": sorted({r["feature_metadata"]["benchmark_version"] for r in rows})[0],
        "split": "grouped task_id",
        "group_key": experiment_group_key(),
        "seed": settings.seed,
        "models": ["M0", "M1", "M2", "M3", "M4"],
        "feature_version": FEATURE_VERSION,
        "sufficiency": asdict(suff),
        "data_provenance": "REAL_GROQ",
        "unresolved_excluded": True,
        "target_definition_version": settings.target_definition_version,
        "baseline_strategy": "training-run pre-abnormal phase observations; source-run T0 boundary; no cross-run wall-clock filtering",
        "bootstrap_iterations": settings.bootstrap_iterations,
    }
    with store.connect() as c:
        c.execute(
            "INSERT INTO experiments VALUES (?,?,datetime('now'))", (exp_id, json.dumps(manifest))
        )
    for mid in manifest["models"]:
        X, y = make_X(rows, mid)
        if len(set(y[tr])) < 2 or len(set(y[va])) < 2 or len(set(y[te])) < 2:
            raise RuntimeError(
                f"Research result unavailable: insufficient class diversity for {mid} across train/validation/test."
            )
        model = fit_model(mid, X[tr], y[tr])
        model.fit(X[tr], y[tr])
        p_val = model.predict_proba(X[va])[:, 1]
        threshold = select_threshold(y[va], p_val)
        p = model.predict_proba(X[te])[:, 1]
        metrics = evaluate_binary(y[te], p, threshold)
        metrics["ece"] = expected_calibration_error(y[te], p)
        test_rows = [rows[int(i)] for i in te]
        actual_escalations = sum(r["target"] == "escalation" for r in test_rows)
        predicted_escalations = sum(float(pi) >= threshold for pi in p)
        false_alarms = sum(
            float(pi) >= threshold and r["target"] == "recovery" for pi, r in zip(p, test_rows)
        )
        missed = sum(
            float(pi) < threshold and r["target"] == "escalation" for pi, r in zip(p, test_rows)
        )
        metrics["warning_coverage"] = predicted_escalations / max(1, actual_escalations)
        metrics["missed_escalation_rate"] = missed / max(1, actual_escalations)
        metrics["false_alarms_per_mission"] = false_alarms / max(
            1, len({r["mission_id"] for r in test_rows})
        )
        leads = [
            r["episode"].horizon_steps - (r["prediction_step"] - r["abnormal_step"])
            for r, pi in zip(test_rows, p)
            if float(pi) >= threshold and r["target"] == "escalation"
        ]
        metrics["median_warning_lead_time"] = float(np.median(leads)) if leads else float("nan")
        metrics["intervention_opportunity"] = float(
            sum(1 for r, pi in zip(test_rows, p) if float(pi) >= threshold)
        )
        for i, pi in zip(te, p):
            r = rows[int(i)]
            with store.connect() as c:
                c.execute(
                    "INSERT INTO predictions (experiment_id,episode_id,model_id,probability_escalation,predicted_outcome,threshold,feature_version) VALUES (?,?,?,?,?,?,?)",
                    (
                        exp_id,
                        r["episode_id"],
                        mid,
                        float(pi),
                        "escalation" if pi >= threshold else "recovery",
                        threshold,
                        FEATURE_VERSION,
                    ),
                )
        groups = np.asarray([rows[int(i)][experiment_group_key()] for i in te])
        metric_fns = {
            "auroc": roc_auc_score,
            "auprc": average_precision_score,
            "f1": lambda yy, pp, t=threshold: f1_score(yy, (pp >= t).astype(int), zero_division=0),
            "brier": brier_score_loss,
        }
        ci = {}
        for name, fn in metric_fns.items():
            try:
                ci[name] = grouped_bootstrap_metric(
                    y[te],
                    p,
                    fn,
                    groups,
                    iterations=settings.bootstrap_iterations,
                    seed=settings.seed,
                )
            except Exception:
                ci[name] = None
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and np.isfinite(v):
                md = {
                    "n_test": len(te),
                    "n_validation": len(va),
                    "split": "grouped task_id",
                    "group_key": experiment_group_key(),
                    "threshold": threshold,
                    "target_definition_version": settings.target_definition_version,
                    "bootstrap": ci.get(k) if k in ci else None,
                }
                _persist_metric(store, exp_id, mid, k, v, md)
    write_manifest(store)
    return exp_id
