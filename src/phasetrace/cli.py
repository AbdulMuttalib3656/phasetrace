from __future__ import annotations

import argparse
import json

from .benchmark import collect, load_tasks, rebuild_episodes
from .config import settings
from .experiments import build_rows, run_experiment
from .leakage import audit_features
from .providers import get_provider
from .reporting import generate_report
from .storage import Store
from .validation import validate_data


def main(argv=None):
    p = argparse.ArgumentParser(prog="phasetrace")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("init")
    sub.add_parser("generate-report")
    b = sub.add_parser("benchmark")
    bs = b.add_subparsers(dest="action")
    c = bs.add_parser("collect")
    c.add_argument("--runs-per-task", type=int, default=1)
    c.add_argument("--runs", type=int)
    c.add_argument("--provider")
    c.add_argument("--task", action="append")
    d = sub.add_parser("data")
    ds = d.add_subparsers(dest="action")
    for n in [
        "validate-data",
        "build-episodes",
        "extract-features",
        "audit-leakage",
        "make-splits",
    ]:
        ds.add_parser(n)
    e = sub.add_parser("experiments")
    es = e.add_subparsers(dest="action")
    for n in ["run", "ablate", "analyze", "report"]:
        es.add_parser(n)
    a = p.parse_args(argv)
    store = Store(settings.db_path)
    if a.cmd == "init":
        for t in load_tasks():
            store.add_task(t)
        print(json.dumps({"database": str(settings.db_path), "tasks": store.count("tasks")}))
        return 0
    if a.cmd == "benchmark" and a.action == "collect":
        try:
            print(
                json.dumps(
                    collect(
                        get_provider(a.provider),
                        store,
                        a.task,
                        runs_per_task=a.runs_per_task,
                        runs=a.runs,
                    ),
                    indent=2,
                )
            )
            return 0
        except RuntimeError as ex:
            print(f"ERROR: {ex}")
            return 2
    if a.cmd == "data" and a.action == "validate-data":
        issues = validate_data(store)
        print(json.dumps(issues, indent=2))
        return 1 if issues else 0
    if a.cmd == "data" and a.action == "build-episodes":
        print(json.dumps({"created": rebuild_episodes(store), "episodes": store.count("episodes")}))
        return 0
    if a.cmd == "data" and a.action == "extract-features":
        print(json.dumps({"features": len(build_rows(store))}))
        return 0
    if a.cmd == "data" and a.action == "audit-leakage":
        issues = audit_features(store)
        print(json.dumps(issues, indent=2))
        return 1 if issues else 0
    if a.cmd == "data" and a.action == "make-splits":
        from .models import grouped_split

        try:
            rows = build_rows(store, False, eligible_only=True)
            from .config import experiment_group_key

            tr, va, te = grouped_split(rows, seed=settings.seed, group_key=experiment_group_key())
            print(
                json.dumps(
                    {
                        "train": len(tr),
                        "validation": len(va),
                        "test": len(te),
                        "group_key": experiment_group_key(),
                    }
                )
            )
            return 0
        except RuntimeError as ex:
            print(f"RESEARCH RESULT UNAVAILABLE: {ex}")
            return 2
    if a.cmd == "experiments" and a.action in {"run", "ablate"}:
        if a.action == "ablate":
            from .ablation import run_latest_ablations

            try:
                print(run_latest_ablations(store))
                return 0
            except RuntimeError as ex:
                print(f"RESEARCH RESULT UNAVAILABLE: {ex}")
                return 2
        try:
            print(run_experiment(store))
            return 0
        except RuntimeError as ex:
            print(f"RESEARCH RESULT UNAVAILABLE: {ex}")
            return 2
    if a.cmd == "experiments" and a.action == "analyze":
        print(
            json.dumps(
                store.query("SELECT model_id,metric,value FROM metrics ORDER BY model_id,metric"),
                indent=2,
            )
        )
        return 0
    if a.cmd == "experiments" and a.action == "report":
        print(generate_report(store))
        return 0
    if a.cmd == "generate-report":
        print(generate_report(store))
        return 0
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
