from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from .config import experiment_group_key, settings
from .models import evaluate_binary, fit_model, make_X, select_threshold
from .statistics import grouped_bootstrap_metric

# A5 is not a genuine ablation because the benchmark contains no controller-proximal
# predictive features. It is therefore explicitly N/A rather than a no-op experiment.
ABLATIONS = [
    "A1_no_lifecycle",
    "A2_phase_identity_only",
    "A3_no_phase_relative",
    "A4_no_recovery_dynamics",
    "A6_phase_permutation",
    "A7_temporal_shuffle",
]
ABLATION_STATUS = {"A5_controller_independent": "NOT_APPLICABLE_NO_CONTROLLER_FEATURES"}
TEMPORAL = [
    "recent_error_rate",
    "recent_success_rate",
    "repeated_tool_rate",
    "same_tool_transition_rate",
    "post_event_error_trend",
    "post_event_success_trend",
    "evidence_recovery_slope",
    "error_reduction",
    "stabilization_signal",
    "post_event_repair_attempts",
    "post_event_failed_repairs",
    "post_event_tool_diversity",
    "post_event_anomaly_count",
]


def transform_rows(rows, kind, seed=42):
    out = []
    for r in rows:
        v = dict(r["values"])
        if kind == "A1_no_lifecycle":
            v["phase"] = ""
            v["phase_time_steps"] = 0
            v["phase_latency_z"] = 0
            v["phase_latency_deviation"] = 0
        elif kind == "A2_phase_identity_only":
            v["phase_time_steps"] = 0
            v["phase_latency_z"] = 0
            v["phase_latency_deviation"] = 0
        elif kind == "A3_no_phase_relative":
            v["phase_latency_z"] = 0
            v["phase_latency_deviation"] = 0
        elif kind == "A4_no_recovery_dynamics":
            for k in [
                "post_event_error_trend",
                "post_event_success_trend",
                "evidence_recovery_slope",
                "error_reduction",
                "stabilization_signal",
                "post_event_repair_attempts",
                "post_event_failed_repairs",
                "post_event_tool_diversity",
                "post_event_action_count",
                "post_event_anomaly_count",
                "observation_window_steps",
            ]:
                v[k] = 0
        elif kind == "A6_phase_permutation":
            # Null: lifecycle-derived representations are reassigned as a block while
            # non-lifecycle behavior remains unchanged. A deterministic row permutation is
            # used within each split so no future/test information crosses split boundaries.
            phases = ["PLANNING", "EXECUTION", "VERIFICATION", "RECOVERY", "COMPLETION"]
            p = v.get("phase")
            v["phase"] = phases[(phases.index(p) + 1) % len(phases)] if p in phases else p
        out.append({**r, "values": v})
    if kind == "A6_phase_permutation" and out:
        rng = np.random.default_rng(seed)
        # Reassign lifecycle scalar representations together; behavior features are untouched.
        keys = ["phase_time_steps", "phase_latency_z", "phase_latency_deviation"]
        source = [dict(r["values"]) for r in out]
        perm = rng.permutation(len(out))
        for j, r in enumerate(out):
            for k in keys:
                r["values"][k] = source[int(perm[j])].get(k, 0)
    if kind == "A7_temporal_shuffle":
        rng = np.random.default_rng(seed)
        for k in TEMPORAL:
            vals = [r["values"].get(k, 0) for r in out]
            rng.shuffle(vals)
            for r, v in zip(out, vals):
                r["values"][k] = v
    return out


def _bootstrap(y, p, groups, threshold, seed=42):
    funcs = {
        "auroc": lambda yy, pp: roc_auc_score(yy, pp),
        "auprc": lambda yy, pp: average_precision_score(yy, pp),
        "f1": lambda yy, pp: f1_score(yy, (pp >= threshold).astype(int), zero_division=0),
        "brier": lambda yy, pp: brier_score_loss(yy, pp),
    }
    out = {}
    for name, fn in funcs.items():
        try:
            out[name] = grouped_bootstrap_metric(
                y, p, fn, groups, iterations=settings.bootstrap_iterations, seed=seed
            )
        except Exception:
            out[name] = None
    return out


def _persist(store, experiment_id, kind, metric, value, metadata):
    if isinstance(value, (int, float)) and np.isfinite(value):
        with store.connect() as c:
            c.execute(
                "INSERT INTO metrics VALUES (?,?,?,?,?)",
                (experiment_id, kind, metric, float(value), json.dumps(metadata)),
            )


def run_ablations(store, experiment_id, rows, tr, va, te):
    for kind in ABLATIONS:
        # A7 is intentionally shuffled independently inside each split to preserve split integrity.
        transformed_tr = transform_rows([rows[int(i)] for i in tr], kind, settings.seed)
        transformed_va = transform_rows([rows[int(i)] for i in va], kind, settings.seed + 1)
        transformed_te = transform_rows([rows[int(i)] for i in te], kind, settings.seed + 2)
        model_id = (
            "M1"
            if kind == "A1_no_lifecycle"
            else "M2"
            if kind == "A2_phase_identity_only"
            else "M3"
            if kind == "A3_no_phase_relative"
            else "M4"
        )
        Xtr, ytr = make_X(transformed_tr, model_id)
        Xva, yva = make_X(transformed_va, model_id)
        Xte, yte = make_X(transformed_te, model_id)
        if len(set(ytr)) < 2 or len(set(yva)) < 2 or len(set(yte)) < 2:
            continue
        model = fit_model(model_id, Xtr, ytr)
        model.fit(Xtr, ytr)
        pva = model.predict_proba(Xva)[:, 1]
        threshold = select_threshold(yva, pva)
        p = model.predict_proba(Xte)[:, 1]
        metrics = evaluate_binary(yte, p, threshold)
        groups = np.asarray([r[experiment_group_key()] for r in transformed_te])
        cis = _bootstrap(yte, p, groups, threshold, settings.seed)
        for i, pi in enumerate(p):
            r = transformed_te[i]
            with store.connect() as c:
                c.execute(
                    "INSERT INTO predictions (experiment_id,episode_id,model_id,probability_escalation,predicted_outcome,threshold,feature_version) VALUES (?,?,?,?,?,?,?)",
                    (
                        experiment_id,
                        r["episode_id"],
                        kind,
                        float(pi),
                        "escalation" if pi >= threshold else "recovery",
                        threshold,
                        "ablation",
                    ),
                )
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and np.isfinite(v):
                _persist(
                    store,
                    experiment_id,
                    kind,
                    k,
                    v,
                    {
                        "ablation": kind,
                        "base_model": model_id,
                        "n_test": len(te),
                        "threshold": threshold,
                        "threshold_selection": "validation_f1",
                        "bootstrap": cis.get(k),
                        "target_definition_version": settings.target_definition_version,
                    },
                )


def ablation_feature_model(model_id, rows, train_idx, test_idx, kind):
    transformed = transform_rows(rows, kind)
    X, y = make_X(transformed, model_id)
    model = fit_model(model_id, X[train_idx], y[train_idx])
    model.fit(X[train_idx], y[train_idx])
    return evaluate_binary(y[test_idx], model.predict_proba(X[test_idx])[:, 1])


def run_latest_ablations(store):
    from .experiments import build_rows
    from .models import grouped_split

    rows = build_rows(store, False, eligible_only=True)
    if not rows or any(r["data_provenance"] != "REAL_GROQ" for r in rows):
        raise RuntimeError(
            "Research result unavailable: ablations require REAL_GROQ episodes only."
        )
    tr, va, te = grouped_split(rows, seed=settings.seed, group_key=experiment_group_key())
    latest = store.query("SELECT experiment_id FROM experiments ORDER BY created_at DESC LIMIT 1")
    if not latest:
        raise RuntimeError("Research result unavailable: run a baseline experiment first.")
    run_ablations(store, latest[0]["experiment_id"], rows, tr, va, te)
    return latest[0]["experiment_id"]
