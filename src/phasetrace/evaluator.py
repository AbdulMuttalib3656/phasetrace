"""Independent evaluator: the trust boundary that decides whether a task succeeded.

The agent never sees the hidden evaluator assets. Only the task's explicitly
allow-listed artifacts are copied into a fresh evaluation directory, so files the
agent creates (``conftest.py``, pytest config, import hooks, ...) cannot influence
the result. Hidden assets are integrity-checked against ``MANIFEST.json``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import uuid
from pathlib import Path

from .config import ROOT, settings
from .execution import LocalWorkspaceExecutor, WorkspaceExecutor
from .schemas import EvaluationResult, TaskSpec, TrajectoryEvent
from .tools import parse_pytest_counts


def recovery_criterion_within_horizon(
    events: list[TrajectoryEvent],
    abnormal_step: int,
    horizon_end_step: int,
    task: TaskSpec | None = None,
) -> bool:
    """Prediction-independent restoration evidence used only for target construction."""
    window = [e for e in events if abnormal_step < e.step_index <= horizon_end_step]
    if not window:
        return False
    if task and task.evaluation_method == "pytest":
        return any(e.event_type == "test_run" and e.success is True for e in window)
    return any(e.event_type == "verification" and e.success is True for e in window)


class IndependentEvaluator:
    """Runs frozen evaluator assets outside the agent-controlled workspace."""

    def __init__(self, store, executor: WorkspaceExecutor | None = None):
        self.store = store
        self.executor = executor or LocalWorkspaceExecutor()
        self.assets_root = ROOT / "benchmark" / "evaluator"
        self.manifest_path = self.assets_root / "MANIFEST.json"

    def _assets(self, task: TaskSpec) -> Path:
        path = self.assets_root / task.task_id
        if not path.is_dir():
            raise FileNotFoundError(f"missing immutable evaluator assets for {task.task_id}")
        manifest = json.loads(self.manifest_path.read_text())
        for rel, digest in manifest["assets"].items():
            asset = ROOT / rel
            if not asset.exists() or hashlib.sha256(asset.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"evaluator asset integrity failure: {rel}")
        return path

    @staticmethod
    def _copy_allowlisted(task: TaskSpec, workspace: Path, eval_root: Path) -> None:
        allowlist = task.expected_artifacts or task.visible_artifacts
        if not allowlist:
            raise RuntimeError(f"no evaluation artifact allowlist defined for {task.task_id}")
        workspace_root = workspace.resolve()
        for rel in allowlist:
            rel_path = Path(rel)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                raise RuntimeError(f"invalid evaluation artifact allowlist entry: {rel}")
            source = (workspace_root / rel_path).resolve()
            if source != workspace_root and workspace_root not in source.parents:
                raise RuntimeError(f"evaluation artifact escapes workspace: {rel}")
            if not source.exists():
                raise RuntimeError(f"expected evaluation artifact missing: {rel}")
            dest = eval_root / rel_path
            if source.is_dir():
                shutil.copytree(source, dest)
            elif source.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, dest)
            else:
                raise RuntimeError(f"unsupported evaluation artifact type: {rel}")

    def _run_pytest(self, task: TaskSpec, workspace: Path) -> dict:
        assets = self._assets(task)
        # Evaluation folders live under the data directory so a containerised server can
        # bind-mount them into sibling sandbox containers through the host Docker daemon.
        scratch = settings.data_dir / "evaluations"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="eval-", dir=scratch) as td:
            eval_root = Path(td) / "evaluation_workspace"
            eval_root.mkdir()
            self._copy_allowlisted(task, workspace, eval_root)
            # The hidden evaluator lives beside, never inside, the evaluation workspace.
            hidden = Path(td) / "hidden_evaluator"
            shutil.copytree(assets, hidden)
            return self.executor.run_evaluation(eval_root, hidden, task.timeout_seconds)

    def evaluate(
        self, mission_id: str, task: TaskSpec, workspace: Path, events: list[TrajectoryEvent]
    ) -> EvaluationResult:
        passed = failed = 0
        reason: str | None = None
        timeout = False
        try:
            if task.evaluation_method == "pytest":
                result = self._run_pytest(task, workspace)
                timeout = bool(result.get("timeout"))
                success = result.get("returncode") == 0 and not timeout
                output = f"{result.get('stdout', '')}\n{result.get('stderr', '')}"
                passed, failed = parse_pytest_counts(output)
                if not success:
                    failed = max(failed, 1)
                    reason = (
                        "timeout"
                        if timeout
                        else (result.get("stdout") or result.get("stderr") or "evaluation failed")[
                            -1000:
                        ]
                    )
            else:
                required = max(1, min(3, len(events)))
                success = len(events) >= required and all(
                    e.success is True for e in events[-required:]
                )
                passed, failed = int(success), int(not success)
                reason = None if success else "required objective evidence not satisfied"
        except TimeoutError:
            success, timeout, reason = False, True, "timeout"
        except Exception as ex:  # evaluator errors are recorded, never raised to the caller
            success, reason = False, f"evaluator_error:{type(ex).__name__}:{ex}"
        status = "success" if success else "timeout" if timeout else "failure"
        evaluation = EvaluationResult(
            evaluation_id=str(uuid.uuid4()),
            mission_id=mission_id,
            task_id=task.task_id,
            final_status=status,
            success=success,
            failure_reason=reason,
            tests_passed=passed,
            tests_failed=failed,
            timeout=timeout,
        )
        self.store.add_evaluation(evaluation)
        return evaluation
