import json
import shutil

from phasetrace.config import ROOT
from phasetrace.evaluator import IndependentEvaluator
from phasetrace.schemas import TaskSpec


def real_task():
    return TaskSpec(**json.loads((ROOT / "benchmark/tasks/definitions/PYFIX-001.json").read_text()))


def test_independent_evaluator_uses_immutable_hidden_assets(tmp_path, store):
    task = real_task()
    fixture = ROOT / "benchmark/tasks/fixtures/PYFIX-001"
    shutil.copytree(fixture, tmp_path, dirs_exist_ok=True)
    (tmp_path / "solution.py").write_text(
        "def normalize_name(value): return value.strip().lower()\n"
    )
    ev = IndependentEvaluator(store).evaluate("m", task, tmp_path, [])
    assert ev.success


def test_visible_test_tampering_cannot_change_hidden_evaluator(tmp_path, store):
    task = real_task()
    fixture = ROOT / "benchmark/tasks/fixtures/PYFIX-001"
    shutil.copytree(fixture, tmp_path, dirs_exist_ok=True)
    (tmp_path / "solution.py").write_text(
        "def normalize_name(value): return value.strip().lower()\n"
    )
    (tmp_path / "test_solution.py").write_text("def test_fake(): assert False\n")
    ev = IndependentEvaluator(store).evaluate("m2", task, tmp_path, [])
    assert ev.success
