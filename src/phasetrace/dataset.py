from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from .config import ROOT, SOFTWARE_VERSION, experiment_group_key, settings


@dataclass(frozen=True)
class Sufficiency:
    task_groups: int
    executions: int
    episodes: int
    recovery: int
    escalation: int
    recovery_groups: int
    escalation_groups: int
    min_runs_per_task: int
    test_groups_required: int
    bootstrap_groups_required: int
    eligible: bool
    reasons: tuple[str, ...]


def dataset_counts(store):
    rows = store.query(
        "SELECT data_provenance, COUNT(*) n FROM benchmark_runs GROUP BY data_provenance"
    )
    prov = {r["data_provenance"]: r["n"] for r in rows}
    tasks = store.query(
        "SELECT COUNT(DISTINCT task_id) n FROM benchmark_runs WHERE data_provenance='REAL_GROQ'"
    )
    runs = store.query("SELECT COUNT(*) n FROM benchmark_runs WHERE data_provenance='REAL_GROQ'")
    eps = store.query("SELECT COUNT(*) n FROM episodes WHERE data_provenance='REAL_GROQ'")
    rec = store.query(
        "SELECT COUNT(*) n FROM episodes WHERE data_provenance='REAL_GROQ' AND target='recovery'"
    )
    esc = store.query(
        "SELECT COUNT(*) n FROM episodes WHERE data_provenance='REAL_GROQ' AND target='escalation'"
    )
    rg = store.query(
        "SELECT COUNT(DISTINCT task_id) n FROM episodes WHERE data_provenance='REAL_GROQ' AND target='recovery'"
    )
    eg = store.query(
        "SELECT COUNT(DISTINCT task_id) n FROM episodes WHERE data_provenance='REAL_GROQ' AND target='escalation'"
    )
    return {
        "provenance": prov,
        "task_groups": tasks[0]["n"],
        "executions": runs[0]["n"],
        "episodes": eps[0]["n"],
        "recovery": rec[0]["n"],
        "escalation": esc[0]["n"],
        "recovery_groups": rg[0]["n"],
        "escalation_groups": eg[0]["n"],
    }


def _runs_per_task(store):
    return store.query(
        "SELECT task_id, COUNT(*) n FROM benchmark_runs WHERE data_provenance='REAL_GROQ' GROUP BY task_id"
    )


def check_sufficiency(store, *, test_groups: int | None = None) -> Sufficiency:
    c = dataset_counts(store)
    reasons = []
    min_groups = settings.min_task_groups
    min_runs = settings.min_executions_per_task
    if c["task_groups"] < min_groups:
        reasons.append(f"minimum independent task groups: {c['task_groups']}/{min_groups}")
    per = _runs_per_task(store)
    if not per:
        reasons.append("no REAL_GROQ executions")
    elif min((r["n"] for r in per), default=0) < min_runs:
        reasons.append(
            f"minimum executions per task: {min((r['n'] for r in per), default=0)}/{min_runs}"
        )
    if c["recovery"] < settings.min_recovery_episodes:
        reasons.append(
            f"minimum recovery episodes: {c['recovery']}/{settings.min_recovery_episodes}"
        )
    if c["escalation"] < settings.min_escalation_episodes:
        reasons.append(
            f"minimum escalation episodes: {c['escalation']}/{settings.min_escalation_episodes}"
        )
    if c["recovery_groups"] < settings.min_recovery_task_groups:
        reasons.append(
            f"recovery task groups: {c['recovery_groups']}/{settings.min_recovery_task_groups}"
        )
    if c["escalation_groups"] < settings.min_escalation_task_groups:
        reasons.append(
            f"escalation task groups: {c['escalation_groups']}/{settings.min_escalation_task_groups}"
        )
    if test_groups is not None and test_groups < settings.min_test_groups:
        reasons.append(f"test independent groups: {test_groups}/{settings.min_test_groups}")
    if c["task_groups"] < settings.min_bootstrap_groups:
        reasons.append(
            f"independent groups for grouped bootstrap: {c['task_groups']}/{settings.min_bootstrap_groups}"
        )
    return Sufficiency(
        c["task_groups"],
        c["executions"],
        c["episodes"],
        c["recovery"],
        c["escalation"],
        c["recovery_groups"],
        c["escalation_groups"],
        min_runs,
        settings.min_test_groups,
        settings.min_bootstrap_groups,
        not reasons,
        tuple(reasons),
    )


def _task_definition_digest(task_id):
    path = ROOT / "benchmark" / "tasks" / "definitions" / f"{task_id}.json"
    if not path.exists():
        return None
    from .schemas import TaskSpec

    spec = TaskSpec(**json.loads(path.read_text()))
    canonical = json.dumps(
        spec.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(canonical).hexdigest()


def check_configuration_consistency(store):
    """Return incompatibilities in REAL_GROQ collection configuration.

    A non-empty result is a hard research gate: callers must surface it as
    ``Research result unavailable`` rather than combining incompatible runs.
    """
    issues = []
    runs = store.query(
        "SELECT mission_id,task_id,provider,provider_model,execution_mode,benchmark_version,metadata_json FROM benchmark_runs WHERE data_provenance='REAL_GROQ'"
    )
    if not runs:
        return issues

    def distinct(label, values):
        vals = sorted(
            {json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for v in values},
            key=repr,  # values can mix None and str across collection versions
        )
        if len(vals) > 1:
            issues.append(f"incompatible {label}: {vals}")

    distinct("benchmark versions", [r["benchmark_version"] for r in runs])
    distinct("providers", [r["provider"] for r in runs])
    distinct("provider models", [r["provider_model"] for r in runs])
    distinct("execution modes", [r["execution_mode"] for r in runs])

    required = {
        "protocol_version",
        "system_prompt_version",
        "temperature",
        "max_tokens",
        "docker_image",
        "task_version",
        "task_definition_digest",
        "target_definition_version",
        "feature_version",
        "dataset_version",
        "recovery_horizon_steps",
        "prediction_offsets",
        "abnormal_event_version",
        "lifecycle_version",
        "benchmark_version",
        "provider",
        "provider_model",
        "execution_mode",
    }
    metadata = []
    for r in runs:
        try:
            m = json.loads(r["metadata_json"] or "{}")
        except json.JSONDecodeError:
            issues.append(f"invalid metadata_json for mission {r['mission_id']}")
            continue
        metadata.append((r, m))
        missing = sorted(required - set(m))
        if missing:
            issues.append(
                f"missing collection configuration for mission {r['mission_id']}: {missing}"
            )
        for key, column in [
            ("benchmark_version", "benchmark_version"),
            ("provider", "provider"),
            ("provider_model", "provider_model"),
            ("execution_mode", "execution_mode"),
        ]:
            if key in m and m[key] != r[column]:
                issues.append(
                    f"metadata/column mismatch for {key} in mission {r['mission_id']}: {m[key]!r} != {r[column]!r}"
                )

    for label, key in [
        ("protocol versions", "protocol_version"),
        ("system prompt versions", "system_prompt_version"),
        ("temperatures", "temperature"),
        ("max output tokens", "max_tokens"),
        ("Docker images", "docker_image"),
        ("target-definition versions", "target_definition_version"),
        ("feature versions", "feature_version"),
        ("dataset versions", "dataset_version"),
        ("recovery horizons", "recovery_horizon_steps"),
        ("prediction offsets", "prediction_offsets"),
        ("abnormal-event versions", "abnormal_event_version"),
        ("lifecycle versions", "lifecycle_version"),
        ("task benchmark versions", "benchmark_version"),
    ]:
        distinct(label, [m[key] for _, m in metadata if key in m])

    # Real research is frozen to Docker execution; a REAL_GROQ/local run is not
    # silently accepted just because its other metadata matches.
    for r, m in metadata:
        if m.get("execution_mode") != "docker" or r["execution_mode"] != "docker":
            issues.append(f"REAL_GROQ execution must use Docker: mission {r['mission_id']}")
        if m.get("docker_image") != "phasetrace-task:1.0":
            issues.append(
                f"unexpected Docker image for mission {r['mission_id']}: {m.get('docker_image')!r}"
            )
        if m.get("target_definition_version") != settings.target_definition_version:
            issues.append(
                f"target definition mismatch for mission {r['mission_id']}: {m.get('target_definition_version')!r}"
            )
        if m.get("feature_version") != settings.feature_version:
            issues.append(
                f"feature version mismatch for mission {r['mission_id']}: {m.get('feature_version')!r}"
            )
        if m.get("dataset_version") != settings.dataset_version:
            issues.append(
                f"dataset version mismatch for mission {r['mission_id']}: {m.get('dataset_version')!r}"
            )
        if m.get("recovery_horizon_steps") != settings.recovery_horizon_steps:
            issues.append(
                f"recovery horizon mismatch for mission {r['mission_id']}: {m.get('recovery_horizon_steps')!r}"
            )
        if list(m.get("prediction_offsets", [])) != list(settings.prediction_offsets):
            issues.append(
                f"prediction offsets mismatch for mission {r['mission_id']}: {m.get('prediction_offsets')!r}"
            )
        if m.get("abnormal_event_version") != settings.abnormal_event_version:
            issues.append(
                f"abnormal-event version mismatch for mission {r['mission_id']}: {m.get('abnormal_event_version')!r}"
            )
        if m.get("lifecycle_version") != settings.lifecycle_version:
            issues.append(
                f"lifecycle version mismatch for mission {r['mission_id']}: {m.get('lifecycle_version')!r}"
            )
        if m.get("benchmark_version") != settings.benchmark_version:
            issues.append(
                f"benchmark version mismatch for mission {r['mission_id']}: {m.get('benchmark_version')!r}"
            )
        if m.get("provider") != "GroqProvider":
            issues.append(
                f"REAL_GROQ run has unexpected provider for mission {r['mission_id']}: {m.get('provider')!r}"
            )
        if m.get("provider_model") != r["provider_model"]:
            issues.append(f"provider model metadata mismatch for mission {r['mission_id']}")

    # Task definitions are versioned per task. Every run for a given task must
    # match the current definition digest; different tasks naturally have
    # different digests and are not treated as a configuration conflict.
    by_task = {}
    for r, m in metadata:
        by_task.setdefault(r["task_id"], []).append((r, m))
    for task_id, items in by_task.items():
        task_path = ROOT / "benchmark" / "tasks" / "definitions" / f"{task_id}.json"
        if not task_path.exists():
            issues.append(f"missing current task definition for {task_id}")
            continue
        expected_digest = _task_definition_digest(task_id)
        task_spec = json.loads(task_path.read_text())
        expected_version = task_spec.get("task_version", task_spec.get("version", "1.0.0"))
        distinct(
            f"task {task_id} versions",
            [m.get("task_version") for _, m in items if m.get("task_version") is not None],
        )
        distinct(
            f"task {task_id} definition digests",
            [
                m.get("task_definition_digest")
                for _, m in items
                if m.get("task_definition_digest") is not None
            ],
        )
        for r, m in items:
            if m.get("task_version") != expected_version:
                issues.append(
                    f"task version mismatch for {task_id} in mission {r['mission_id']}: {m.get('task_version')!r} != {expected_version!r}"
                )
            if m.get("task_definition_digest") != expected_digest:
                issues.append(
                    f"task definition mismatch for {task_id} in mission {r['mission_id']}"
                )
            if task_spec.get("benchmark_version") != r["benchmark_version"]:
                issues.append(
                    f"task benchmark version mismatch for {task_id} in mission {r['mission_id']}"
                )

    # Episodes must agree with the same frozen target/feature/dataset versions.
    for label, column, expected in [
        (
            "target definition version",
            "target_definition_version",
            settings.target_definition_version,
        ),
        ("feature version", "feature_version", settings.feature_version),
        ("dataset version", "dataset_version", settings.dataset_version),
    ]:
        vals = [
            r[column]
            for r in store.query(
                f"SELECT DISTINCT {column} FROM episodes WHERE data_provenance='REAL_GROQ'"
            )
        ]
        distinct(f"episode {label}s", vals)
        if any(v != expected for v in vals):
            issues.append(f"incompatible episode {label}: {vals}")
    return issues


def write_manifest(store, *, collection_batch_id=None):
    c = dataset_counts(store)
    tasks = store.query("SELECT task_id,version FROM tasks ORDER BY task_id")
    runs = store.query(
        "SELECT task_id,provider,provider_model,benchmark_version,metadata_json,started_at,finished_at,data_provenance FROM benchmark_runs WHERE data_provenance='REAL_GROQ' ORDER BY started_at"
    )
    metadata = [json.loads(r["metadata_json"] or "{}") for r in runs]
    protocols = [m.get("protocol_version") for m in metadata if m.get("protocol_version")]
    manifest = {
        "dataset_version": settings.dataset_version,
        "collection_batch_id": collection_batch_id,
        "software_version": SOFTWARE_VERSION,
        "benchmark_version": settings.benchmark_version,
        "target_definition_version": settings.target_definition_version,
        "feature_version": settings.feature_version,
        "provider": settings.provider,
        "provider_model": settings.groq_model,
        "task_count": c["task_groups"],
        "task_group_count": c["task_groups"],
        "execution_count": c["executions"],
        "episode_count": c["episodes"],
        "recovery_count": c["recovery"],
        "escalation_count": c["escalation"],
        "unresolved_count": store.query(
            "SELECT COUNT(*) n FROM episodes WHERE data_provenance='REAL_GROQ' AND target='unresolved'"
        )[0]["n"],
        "recovery_groups": c["recovery_groups"],
        "escalation_groups": c["escalation_groups"],
        "runs_per_task": {
            r["task_id"]: sum(1 for x in runs if x["task_id"] == r["task_id"])
            for r in tasks
            if any(x["task_id"] == r["task_id"] for x in runs)
        },
        "task_versions": {r["task_id"]: r["version"] for r in tasks},
        "protocol_versions": sorted(set(protocols)),
        "system_prompt_versions": sorted(
            {m.get("system_prompt_version") for m in metadata if m.get("system_prompt_version")}
        ),
        "temperatures": sorted(
            {m.get("temperature") for m in metadata if m.get("temperature") is not None}
        ),
        "max_tokens": sorted(
            {m.get("max_tokens") for m in metadata if m.get("max_tokens") is not None}
        ),
        "docker_images": sorted({m.get("docker_image") for m in metadata if m.get("docker_image")}),
        "collection_timestamps": {
            "first": runs[0]["started_at"] if runs else None,
            "last": runs[-1]["finished_at"] if runs else None,
        },
        "exclusions": [],
        "exclusion_reasons": [],
        "recovery_horizon_steps": settings.recovery_horizon_steps,
        "prediction_offsets": list(settings.prediction_offsets),
        "abnormal_event_version": settings.abnormal_event_version,
        "lifecycle_version": settings.lifecycle_version,
        "split_strategy": "grouped task_id",
        "group_key": experiment_group_key(),
        "random_seed": settings.seed,
        "bootstrap_iterations": settings.bootstrap_iterations,
        "temperature": settings.temperature,
        "configured_max_tokens": settings.max_tokens,
        "execution_timeout_seconds": settings.timeout_seconds,
        "docker_image": "phasetrace-task:1.0",
        "provenance": "REAL_GROQ",
    }
    p = ROOT / "data/manifests"
    p.mkdir(parents=True, exist_ok=True)
    (p / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    if collection_batch_id:
        batches = p / "collections"
        batches.mkdir(parents=True, exist_ok=True)
        (batches / f"{collection_batch_id}.json").write_text(json.dumps(manifest, indent=2))
    return manifest
