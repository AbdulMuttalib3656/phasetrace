from __future__ import annotations

import json
import shutil
import uuid

from .abnormal import RULE_VERSION, detect_abnormal
from .agent import AgentRunner
from .config import ROOT, settings
from .dataset import write_manifest
from .episodes import build_episodes
from .evaluator import IndependentEvaluator
from .execution import get_executor
from .schemas import TaskSpec


def load_tasks(ids=None):
    wanted = set(ids or [])
    out = []
    for p in sorted((ROOT / "benchmark/tasks/definitions").glob("*.json")):
        d = json.loads(p.read_text())
        if not wanted or d["task_id"] in wanted:
            out.append(TaskSpec(**d))
    return out


def _prepare(task):
    workspace = settings.workspace_dir / str(uuid.uuid4())
    workspace.mkdir(parents=True, exist_ok=True)
    fixture = ROOT / "benchmark/tasks/fixtures" / task.task_id
    if fixture.exists():
        for p in fixture.rglob("*"):
            q = workspace / p.relative_to(fixture)
            q.parent.mkdir(parents=True, exist_ok=True)
            if p.is_file():
                shutil.copy2(p, q)
    return workspace


def collect(provider, store, task_ids=None, runs_per_task=1, runs=None):
    tasks = load_tasks(task_ids)
    if not tasks:
        raise RuntimeError("no benchmark tasks selected")
    if runs is not None:
        if len(tasks) != 1:
            raise RuntimeError("--runs requires exactly one --task")
        runs_per_task = runs
    if runs_per_task < 1:
        raise ValueError("runs_per_task must be >= 1")
    requested = len(tasks) * runs_per_task
    if requested > settings.max_runs:
        raise RuntimeError(
            f"requested {requested} executions exceeds PHASETRACE_MAX_RUNS={settings.max_runs}"
        )
    results = []
    collection_batch_id = str(uuid.uuid4())
    for task in tasks:
        for run_number in range(runs_per_task):
            workspace = _prepare(task)
            executor = get_executor(settings.executor)
            mission = None
            try:
                runner = AgentRunner(
                    provider,
                    store,
                    workspace,
                    max_steps=settings.max_steps,
                    executor=executor,
                    benchmark_version=settings.benchmark_version,
                )
                mission, events = runner.run(task)
                evaluation = IndependentEvaluator(store, executor).evaluate(
                    mission, task, workspace, events
                )
                for ae in detect_abnormal(events):
                    with store.connect() as c:
                        c.execute(
                            "INSERT INTO abnormal_events (mission_id,task_id,step_index,event_type,rule_version) VALUES (?,?,?,?,?)",
                            (mission, task.task_id, ae.step_index, ae.event_type, RULE_VERSION),
                        )
                provenance = (
                    "REAL_GROQ" if provider.__class__.__name__ == "GroqProvider" else "MOCK"
                )
                with store.connect() as c:
                    existing = c.execute(
                        "SELECT metadata_json FROM benchmark_runs WHERE mission_id=?", (mission,)
                    ).fetchone()
                    metadata = json.loads(existing[0] or "{}") if existing else {}
                    metadata.update({"run_number": run_number + 1, "runs_per_task": runs_per_task})
                    c.execute(
                        "UPDATE benchmark_runs SET metadata_json=? WHERE mission_id=?",
                        (json.dumps(metadata, sort_keys=True), mission),
                    )
                eps = build_episodes(
                    events,
                    evaluation,
                    settings.recovery_horizon_steps,
                    settings.prediction_offsets,
                    task=task,
                    data_provenance=provenance,
                    dataset_version=settings.dataset_version,
                    mission_max_steps=settings.max_steps,
                )
                for ep in eps:
                    store.add_episode(ep)
                results.append(
                    {
                        "mission_id": mission,
                        "task_id": task.task_id,
                        "run_number": run_number + 1,
                        "abnormal_events": len(detect_abnormal(events)),
                        "episodes": len(eps),
                        "outcome": next(
                            (ep.target for ep in eps if ep.target != "unresolved"), "unresolved"
                        ),
                        "data_provenance": provenance,
                    }
                )
            finally:
                if workspace.exists():
                    if settings.preserve_workspaces and mission:
                        dest = ROOT / "artifacts" / "workspaces" / mission
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(workspace), str(dest))
                    else:
                        shutil.rmtree(workspace, ignore_errors=True)
    write_manifest(store, collection_batch_id=collection_batch_id)
    return results


def rebuild_episodes(store):
    from .episodes import build_episodes
    from .experiments import _events

    created = 0
    for run in store.query(
        "SELECT mission_id,task_id,data_provenance,benchmark_version FROM benchmark_runs"
    ):
        ev = store.query(
            "SELECT * FROM evaluations WHERE mission_id=? ORDER BY evaluation_timestamp DESC LIMIT 1",
            (run["mission_id"],),
        )
        if not ev:
            continue
        from .schemas import EvaluationResult

        evaluation = EvaluationResult(**ev[0])
        events = _events(store, run["mission_id"])
        task_row = store.query("SELECT spec_json FROM tasks WHERE task_id=?", (run["task_id"],))
        task = TaskSpec(**json.loads(task_row[0]["spec_json"])) if task_row else None
        for ep in build_episodes(
            events,
            evaluation,
            settings.recovery_horizon_steps,
            settings.prediction_offsets,
            task=task,
            data_provenance=run["data_provenance"],
            dataset_version=run["benchmark_version"],
            mission_max_steps=settings.max_steps,
        ):
            store.add_episode(ep)
            created += 1
    return created
