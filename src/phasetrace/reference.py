"""Reference repairs used by the deterministic DEMO agent.

Each benchmark task may ship a known-good solution under
``benchmark/reference/<TASK_ID>/``. These files are only read by the
``ReferenceProvider``; they are never visible to real agents or the evaluator.
"""

from __future__ import annotations

from .config import ROOT

REFERENCE_ROOT = ROOT / "benchmark" / "reference"


def reference_repairs(task_id: str) -> list[tuple[str, str]]:
    """Return ``[(artifact_path, content), ...]`` for a task's reference repair."""
    folder = REFERENCE_ROOT / task_id
    if not folder.is_dir():
        return []
    return [
        (p.relative_to(folder).as_posix(), p.read_text(encoding="utf-8"))
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    ]


def has_reference_repair(task_id: str) -> bool:
    return bool(reference_repairs(task_id))
