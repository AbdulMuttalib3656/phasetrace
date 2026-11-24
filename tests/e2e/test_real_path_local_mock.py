import json
import shutil

from phasetrace.abnormal import detect_abnormal
from phasetrace.agent import AgentRunner
from phasetrace.config import ROOT
from phasetrace.episodes import build_episodes
from phasetrace.evaluator import IndependentEvaluator
from phasetrace.execution import LocalWorkspaceExecutor
from phasetrace.providers import LLMProvider
from phasetrace.schemas import TaskSpec


class ScriptedProvider(LLMProvider):
    def __init__(self):
        self.i = 0

    def complete(self, system, user):
        seq = [
            '{"action":"run tests","tool":"run_tests","arguments":{},"rationale":"establish baseline"}',
            '{"action":"inspect","tool":"read_file","arguments":{"path":"solution.py"},"rationale":"inspect failure"}',
            '{"action":"repair","tool":"write_file","arguments":{"path":"solution.py","content":"def normalize_name(value):\\n    return value.strip().lower()\\n"},"rationale":"apply repair"}',
            '{"action":"verify","tool":"run_tests","arguments":{},"rationale":"verify repair"}',
        ]
        x = seq[min(self.i, len(seq) - 1)]
        self.i += 1
        return x


def test_full_local_execution_to_episode(tmp_path, store):
    task = TaskSpec(**json.loads((ROOT / "benchmark/tasks/definitions/PYFIX-001.json").read_text()))
    shutil.copytree(ROOT / "benchmark/tasks/fixtures/PYFIX-001", tmp_path, dirs_exist_ok=True)
    mission, events = AgentRunner(
        ScriptedProvider(), store, tmp_path, max_steps=4, executor=LocalWorkspaceExecutor()
    ).run(task)
    ev = IndependentEvaluator(store).evaluate(mission, task, tmp_path, events)
    assert ev.success and detect_abnormal(events)
    episodes = build_episodes(events, ev, 12, (1, 3), task=task)
    assert episodes and all(e.prediction_step > e.abnormal_step for e in episodes)
