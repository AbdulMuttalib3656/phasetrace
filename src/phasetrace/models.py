from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import experiment_group_key

MODEL_FEATURES = {
    "M0": ["position_fraction"],
    "M1": [
        "position_fraction",
        "recent_tool_calls",
        "tool_diversity",
        "repeated_tool_rate",
        "same_tool_transition_rate",
        "recent_error_rate",
        "recent_success_rate",
        "mean_latency_ms",
        "contradiction_count",
        "repair_attempts",
    ],
    "M2": [
        "position_fraction",
        "recent_tool_calls",
        "tool_diversity",
        "repeated_tool_rate",
        "same_tool_transition_rate",
        "recent_error_rate",
        "recent_success_rate",
        "mean_latency_ms",
        "contradiction_count",
        "repair_attempts",
        "phase",
    ],
    "M3": [
        "position_fraction",
        "recent_tool_calls",
        "tool_diversity",
        "repeated_tool_rate",
        "same_tool_transition_rate",
        "recent_error_rate",
        "recent_success_rate",
        "mean_latency_ms",
        "contradiction_count",
        "repair_attempts",
        "phase",
        "phase_time_steps",
        "phase_latency_z",
        "phase_latency_deviation",
    ],
    "M4": [
        "position_fraction",
        "recent_tool_calls",
        "tool_diversity",
        "repeated_tool_rate",
        "same_tool_transition_rate",
        "recent_error_rate",
        "recent_success_rate",
        "mean_latency_ms",
        "contradiction_count",
        "repair_attempts",
        "phase",
        "phase_time_steps",
        "phase_latency_z",
        "phase_latency_deviation",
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
    ],
}
PHASES = ["PLANNING", "EXECUTION", "VERIFICATION", "RECOVERY", "COMPLETION"]


def make_X(rows, model):
    cols = MODEL_FEATURES[model]
    X = []
    y = []
    for r in rows:
        if r.get("target") not in {"recovery", "escalation"}:
            continue
        v = r["values"]
        row = []
        for c in cols:
            if c == "phase":
                row += [float(v.get("phase") == p) for p in PHASES]
            else:
                row.append(float(v.get(c, 0)))
        X.append(row)
        y.append(int(r["target"] == "escalation"))
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def grouped_split(rows, seed=42, test_size=0.2, val_size=0.2, group_key=None):
    group_key = group_key or experiment_group_key()
    missing = [i for i, r in enumerate(rows) if group_key not in r]
    if missing:
        raise RuntimeError(
            f"Research result unavailable: configured group key {group_key!r} is missing from row representation."
        )
    groups = np.asarray([r[group_key] for r in rows])
    idx = np.arange(len(rows))
    if len(set(groups)) < 3:
        raise RuntimeError(
            "Research result unavailable: at least 3 independent groups are required."
        )
    g = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trv, te = next(g.split(idx, groups=groups))
    g2 = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=seed)
    tr, va = next(g2.split(trv, groups=groups[trv]))
    return trv[tr], trv[va], te


def fit_model(model_id, X, y):
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )


def evaluate_binary(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    out = {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
    }
    out["auroc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    out["auprc"] = float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    out["tn"], out["fp"], out["fn"], out["tp"] = [
        int(x) for x in confusion_matrix(y, pred, labels=[0, 1]).ravel()
    ]
    return out


def select_threshold(y, p):
    candidates = np.unique(
        np.concatenate(([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95], p))
    )
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def expected_calibration_error(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if np.any(mask):
            ece += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


RUNTIME_MODEL_VERSION = "RUNTIME-HEURISTIC-1.0.0"
RUNTIME_THRESHOLD = 0.50


def runtime_predict(features: dict, threshold: float = RUNTIME_THRESHOLD) -> dict:
    """Predict escalation from prediction-time behavioral features only.

    This is a product runtime estimator, not a research result and not a trained
    benchmark model. It deliberately consumes the same feature representation
    used by the research model ladder while remaining usable before a REAL_GROQ
    training set exists.
    """

    def n(name, default=0.0):
        try:
            return float(features.get(name, default) or default)
        except (TypeError, ValueError):
            return float(default)

    # Transparent, versioned score over the existing M3/M4 feature family.
    # All inputs are observable by the prediction timestamp.
    score = (
        -1.10
        + 2.35 * n("recent_error_rate")
        + 0.45 * n("repeated_tool_rate")
        + 0.30 * n("same_tool_transition_rate")
        + 0.18 * n("phase_time_steps") / 5.0
        + 0.40 * max(0.0, n("post_event_error_trend"))
        - 0.75 * max(0.0, n("post_event_success_trend"))
        - 0.45 * max(0.0, n("stabilization_signal"))
        + 0.20 * n("post_event_anomaly_count")
        - 0.08 * n("post_event_repair_attempts")
    )
    probability = float(1.0 / (1.0 + np.exp(-score)))
    probability = max(0.01, min(0.99, probability))
    return {
        "model_id": RUNTIME_MODEL_VERSION,
        "probability_escalation": probability,
        "predicted_outcome": "escalation" if probability >= threshold else "recovery",
        "threshold": float(threshold),
        "feature_version": "2.3.0",
        "predictor_type": "heuristic",
    }
