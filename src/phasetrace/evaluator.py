from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import uuid
from pathlib import Path

from .config import ROOT
from .execution import DockerWorkspaceExecutor, LocalWorkspaceExecutor, WorkspaceExecutor
from .schemas import EvaluationResult, TaskSpec, TrajectoryEvent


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
            p = ROOT / rel
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"evaluator asset integrity failure: {rel}")
        return path

    def _run_pytest(self, task: TaskSpec, workspace: Path):
        assets = self._assets(task)
        with tempfile.TemporaryDirectory(prefix="phasetrace-eval-") as td:
            eval_root = Path(td) / "evaluation_workspace"
            eval_root.mkdir()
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
            hidden = Path(td) / "hidden_evaluator"
            shutil.copytree(assets, hidden)
            # The evaluator directory is never placed inside the agent workspace.
            # Only explicitly allowlisted task artifacts are copied into evaluation_workspace.
            if isinstance(self.executor, DockerWorkspaceExecutor):
                result = self.executor.evaluate_immutable(eval_root, hidden, task.timeout_seconds)
            else:
                # Local mode is explicitly the non-isolated development fallback.
                # Running pytest in-process avoids a second interpreter startup for
                # product demos while the Docker path remains the isolated evaluator.
                import contextlib
                import io
                import os
                import sys

                import pytest

                old_cwd = os.getcwd()
                # Product-local pytest may already have imported an artifact module
                # (for example ``solution``). Remove workspace-loaded modules so
                # the independent evaluator imports the copied artifact afresh.
                eval_roots = (str(workspace_root), str(eval_root))
                artifact_module_names = {
                    Path(rel).stem for rel in allowlist if str(rel).endswith(".py")
                } | {p.stem for p in hidden.rglob("*.py")}
                for module_name, module in list(sys.modules.items()):
                    module_file = getattr(module, "__file__", None)
                    if module_name in artifact_module_names or (
                        module_file
                        and any(
                            str(Path(module_file).resolve()).startswith(r + os.sep)
                            for r in eval_roots
                        )
                    ):
                        sys.modules.pop(module_name, None)
                out, err = io.StringIO(), io.StringIO()
                try:
                    sys.path.insert(0, str(eval_root))
                    os.chdir(eval_root)
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                        rc = pytest.main(["-q", str(hidden)])
                    result = {
                        "returncode": int(rc),
                        "stdout": out.getvalue()[-12000:],
                        "stderr": err.getvalue()[-12000:],
                    }
                finally:
                    os.chdir(old_cwd)
                    try:
                        sys.path.remove(str(eval_root))
                    except ValueError:
                        pass
            return result

    def evaluate(self, mission_id, task: TaskSpec, workspace: Path, events: list[TrajectoryEvent]):
        passed = failed = 0
        reason = None
        timeout = False
        try:
            if task.evaluation_method == "pytest":
                result = self._run_pytest(task, workspace)
                success = result.get("returncode") == 0
                passed = int(success)
                failed = int(not success)
                reason = (
                    None
                    if success
                    else (
                        result.get("stderr")
                        or result.get("stdout")
                        or result.get("error", "evaluation failed")
                    )[-1000:]
                )
            else:
                required = max(1, min(3, len(events)))
                success = len(events) >= required and all(
                    e.success is True for e in events[-required:]
                )
                passed = int(success)
                failed = int(not success)
                reason = None if success else "required objective evidence not satisfied"
        except TimeoutError:
            success = False
            timeout = True
            reason = "timeout"
        except Exception as ex:
            success = False
            reason = f"evaluator_error:{type(ex).__name__}:{ex}"
        status = "success" if success else "timeout" if timeout else "failure"
        ev = EvaluationResult(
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
        self.store.add_evaluation(ev)
        return ev
