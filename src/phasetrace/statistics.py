from __future__ import annotations

import numpy as np


def grouped_bootstrap_metric(y, p, metric_fn, groups, iterations=1000, seed=42):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    if len(unique) < 3:
        raise ValueError("insufficient independent groups for bootstrap uncertainty")
    vals = []
    for _ in range(iterations):
        sample = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([np.flatnonzero(groups == g) for g in sample])
        try:
            vals.append(float(metric_fn(y[idx], p[idx])))
        except Exception:
            continue
    if len(vals) < max(20, iterations // 10):
        raise ValueError("insufficient valid bootstrap replicates")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "estimate": float(metric_fn(y, p)),
        "lower": float(lo),
        "upper": float(hi),
        "n_groups": int(len(unique)),
        "iterations": int(iterations),
        "seed": int(seed),
        "valid_replicates": int(len(vals)),
    }
