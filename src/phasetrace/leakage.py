from __future__ import annotations

import json

from .config import experiment_group_key

FORBIDDEN = {
    "target",
    "outcome",
    "final_status",
    "failure_reason",
    "evaluation_success",
    "rollback_reason",
    "controller_decision",
    "success_future",
    "future_success",
    "future_outcome",
    "completion_status",
}


def _audit_baseline_sources(meta, episode_id):
    issues = []
    if meta.get("baseline_split") == "test" or meta.get("baseline_split") == "validation":
        issues.append({"episode_id": episode_id, "reason": "non-training baseline source"})
    if meta.get("baseline_future_dependency"):
        issues.append({"episode_id": episode_id, "reason": "baseline declares future dependency"})
    if (
        meta.get("baseline_scope") == "training_pre_abnormal_historical_prefix"
        and meta.get("baseline_time_boundary") != "source_run_T0_exclusive"
    ):
        issues.append(
            {"episode_id": episode_id, "reason": "invalid pre-abnormal baseline boundary metadata"}
        )
    for bound in meta.get("baseline_source_bounds", []):
        if (
            bound.get("max_step") is not None
            and bound.get("source_t0_step") is not None
            and bound["max_step"] >= bound["source_t0_step"]
        ):
            issues.append(
                {
                    "episode_id": episode_id,
                    "reason": "baseline contains source-run post-abnormal observation",
                    "source_run": bound.get("mission_id"),
                }
            )
    return issues


def audit_features(store):
    issues = []
    for r in store.query("SELECT * FROM features"):
        vals = json.loads(r["values_json"])
        meta = json.loads(r["feature_metadata_json"])
        availability = int(meta.get("availability_step", -1))
        issues.extend(_audit_baseline_sources(meta, r["episode_id"]))
        if meta.get("baseline_max_timestamp"):
            issues.append(
                {
                    "episode_id": r["episode_id"],
                    "reason": "global baseline timestamp is prohibited; use per-source bounds",
                }
            )
        for k, v in vals.items():
            kl = k.lower()
            if kl in FORBIDDEN or any(x in kl for x in ("future_", "target_", "outcome_")):
                issues.append(
                    {
                        "episode_id": r["episode_id"],
                        "feature": k,
                        "reason": "target/future-derived feature name",
                    }
                )
            if (
                isinstance(v, dict)
                and v.get("timestamp") is not None
                and int(v.get("timestamp")) > availability
            ):
                issues.append(
                    {
                        "episode_id": r["episode_id"],
                        "feature": k,
                        "reason": "feature timestamp exceeds prediction boundary",
                    }
                )
        if meta.get("target_derived") or meta.get("controller_proximal"):
            issues.append({"episode_id": r["episode_id"], "reason": "prohibited metadata"})
        if meta.get("max_source_step", availability) > availability:
            issues.append(
                {
                    "episode_id": r["episode_id"],
                    "reason": "source event occurs after prediction boundary",
                }
            )
    return issues


def audit_baseline_metadata(rows):
    issues = []
    for r in rows:
        issues.extend(_audit_baseline_sources(r.get("feature_metadata", {}), r["episode_id"]))
    return issues


def audit_splits(rows, splits):
    seen = {}
    issues = []
    for name, idxs in splits.items():
        for i in idxs:
            g = rows[int(i)][experiment_group_key()]
            if g in seen and seen[g] != name:
                issues.append({"group": g, "splits": [seen[g], name]})
            seen[g] = name
    return issues
