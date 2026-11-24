from __future__ import annotations

from .config import settings
from .dataset import check_configuration_consistency, check_sufficiency
from .leakage import audit_features


def validate_data(store):
    issues = []
    for r in store.query(
        "SELECT mission_id, COUNT(*) n FROM trajectory_events GROUP BY mission_id"
    ):
        if r["n"] == 0:
            issues.append({"mission_id": r["mission_id"], "reason": "empty trajectory"})
    for r in store.query(
        "SELECT e.episode_id FROM episodes e LEFT JOIN evaluations v ON e.mission_id=v.mission_id WHERE v.mission_id IS NULL"
    ):
        issues.append(
            {"episode_id": r["episode_id"], "reason": "episode missing independent evaluation"}
        )
    for r in store.query("SELECT mission_id,data_provenance FROM benchmark_runs"):
        if r["data_provenance"] not in {"REAL_GROQ", "MOCK", "SYNTHETIC", "DEMO"}:
            issues.append({"mission_id": r["mission_id"], "reason": "invalid provenance"})
    for r in store.query(
        "SELECT episode_id,target,target_status,target_definition_version,horizon_steps,abnormal_step,prediction_step FROM episodes"
    ):
        if r["target_definition_version"] != settings.target_definition_version:
            issues.append(
                {"episode_id": r["episode_id"], "reason": "target definition version mismatch"}
            )
        if r["prediction_step"] <= r["abnormal_step"]:
            issues.append(
                {"episode_id": r["episode_id"], "reason": "prediction must occur after T0"}
            )
        if r["target"] == "unresolved" and r["target_status"] != "censored":
            issues.append(
                {"episode_id": r["episode_id"], "reason": "unresolved episode must be censored"}
            )
        if r["target"] in {"recovery", "escalation"} and r["target_status"] != "confirmed":
            issues.append(
                {"episode_id": r["episode_id"], "reason": "labeled episode must be confirmed"}
            )
    issues.extend(audit_features(store))
    return issues


def research_ready(store, *, test_groups=None):
    runs = store.query("SELECT DISTINCT data_provenance FROM benchmark_runs")
    if not runs:
        return False, "no benchmark runs"
    if any(r["data_provenance"] != "REAL_GROQ" for r in runs):
        return (
            False,
            "dataset contains non-REAL_GROQ runs; final research requires a real-only dataset",
        )
    if any(
        r["data_provenance"] != "REAL_GROQ"
        for r in store.query("SELECT DISTINCT data_provenance FROM episodes")
    ):
        return False, "episodes contain non-REAL_GROQ provenance"
    issues = validate_data(store)
    if issues:
        return False, f"data validation failed: {issues[0]}"
    config_issues = check_configuration_consistency(store)
    if config_issues:
        return False, "incompatible collection configurations: " + "; ".join(config_issues)
    suff = check_sufficiency(store, test_groups=test_groups)
    if not suff.eligible:
        return False, "dataset sufficiency gate failed: " + "; ".join(suff.reasons)
    return True, ""
