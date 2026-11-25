"""Workspace executors: where agent tools and evaluations physically run."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

from .config import ROOT
from .tools import ALLOWED, execute_tool, pytest_command, run_sandboxed, validate_command

TASK_IMAGE = "phasetrace-task:1.0"
TASK_DOCKERFILE = ROOT / "docker" / "Dockerfile.task"


class WorkspaceExecutor:
    image: str | None = None

    def prepare(self) -> None:
        """Make the executor ready (e.g. build images). Called once per mission."""

    def execute(self, root: Path, name: str, args: dict, timeout: int) -> dict:
        raise NotImplementedError

    def run_evaluation(self, eval_root: Path, hidden_root: Path, timeout: int) -> dict:
        raise NotImplementedError

    @property
    def is_isolated(self) -> bool:
        return False


class LocalWorkspaceExecutor(WorkspaceExecutor):
    """Runs tools on the host in a scrubbed subprocess (development / reference runs)."""

    def execute(self, root, name, args, timeout):
        return execute_tool(root, name, args, timeout)

    def run_evaluation(self, eval_root, hidden_root, timeout):
        cmd = pytest_command("--rootdir", str(hidden_root), str(hidden_root))
        return run_sandboxed(cmd, eval_root, timeout)


# Script executed inside the task container for each tool call.
_CONTAINER_TOOL_SCRIPT = r"""
import base64, json, os, subprocess, sys
p = json.loads(base64.b64decode(sys.argv[1]))
name, a, root = p["name"], p["args"], "/workspace"
def safe(rel):
    q = os.path.realpath(os.path.join(root, rel))
    if not (q == root or q.startswith(root + os.sep)):
        raise PermissionError("path escapes workspace")
    return q
try:
    if name == "list_files":
        files = sorted(os.path.relpath(os.path.join(d, f), root)
                       for d, dirs, fs in os.walk(root) if "__pycache__" not in d for f in fs)
        result = {"files": files[:200], "returncode": 0}
    elif name == "read_file":
        result = {"content": open(safe(a["path"]), encoding="utf-8").read()[:20000], "returncode": 0}
    elif name == "write_file":
        q = safe(a["path"]); os.makedirs(os.path.dirname(q), exist_ok=True)
        open(q, "w", encoding="utf-8").write(a.get("content", ""))
        result = {"written": a["path"], "returncode": 0}
    else:
        argv = p["argv"]
        cp = subprocess.run(argv, cwd=root, capture_output=True, text=True,
            encoding="utf-8",
            errors="replace", timeout=int(p["timeout"]))
        result = {"returncode": cp.returncode, "stdout": cp.stdout[-12000:], "stderr": cp.stderr[-12000:]}
except subprocess.TimeoutExpired:
    result = {"returncode": 124, "stderr": "timed out", "timeout": True}
except Exception as e:
    result = {"returncode": 1, "error": type(e).__name__ + ": " + str(e)}
print(json.dumps(result))
"""

_image_lock = threading.Lock()


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def ensure_task_image(image: str = TASK_IMAGE) -> None:
    """Build the sandbox image on first use if it is not present locally."""
    with _image_lock:
        present = subprocess.run(["docker", "image", "inspect", image], capture_output=True)
        if present.returncode == 0:
            return
        build = subprocess.run(
            [
                "docker",
                "build",
                "-t",
                image,
                "-f",
                str(TASK_DOCKERFILE),
                str(TASK_DOCKERFILE.parent),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
        if build.returncode != 0:
            raise RuntimeError(f"failed to build sandbox image {image}: {build.stderr[-2000:]}")


class DockerWorkspaceExecutor(WorkspaceExecutor):
    """Executes every agent tool inside a disposable, network-less container."""

    image = TASK_IMAGE
    _SANDBOX_FLAGS = [
        "--rm",
        "--network",
        "none",
        "--cpus",
        "1.0",
        "--memory",
        "512m",
        "--pids-limit",
        "128",
        "--read-only",
        "--tmpfs",
        "/tmp:size=64m",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
    ]

    def prepare(self) -> None:
        if not docker_available():
            raise RuntimeError("Docker is not available; start Docker or use the local executor")
        ensure_task_image(self.image)

    def _docker(self, mounts: list[str], command: list[str], timeout: int) -> dict:
        started = time.perf_counter()
        name = f"phasetrace-{uuid.uuid4().hex[:12]}"
        try:
            cp = subprocess.run(
                [
                    "docker",
                    "run",
                    "--name",
                    name,
                    *self._SANDBOX_FLAGS,
                    *mounts,
                    "-w",
                    "/workspace",
                    self.image,
                    *command,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            # Never leave a runaway sandbox behind; a hung daemon must not hang the mission.
            try:
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)
            except subprocess.TimeoutExpired:
                pass
            return {
                "returncode": 124,
                "stdout": "",
                "stderr": "sandbox timed out",
                "timeout": True,
                "latency_ms": (time.perf_counter() - started) * 1000,
            }
        out = cp.stdout[-20000:]
        try:
            result = json.loads(out)
        except json.JSONDecodeError:
            result = {"returncode": cp.returncode, "stdout": out, "stderr": cp.stderr[-12000:]}
        result.setdefault("returncode", cp.returncode)
        result["latency_ms"] = (time.perf_counter() - started) * 1000
        return result

    def execute(self, root: Path, name: str, args: dict, timeout: int) -> dict:
        if name not in ALLOWED:
            raise ValueError(f"tool not allowed: {name}")
        payload = {"name": name, "args": args or {}, "timeout": timeout}
        if name == "run_tests":
            payload["argv"] = ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
        elif name == "run_command":
            argv = validate_command(str((args or {}).get("command", "")).strip())
            payload["argv"] = (
                ["python", *argv[1:]] if argv[0].endswith(("python", "python.exe")) else argv
            )
        encoded = base64.b64encode(json.dumps(payload).encode()).decode()
        mount = ["-v", f"{root.resolve()}:/workspace:rw"]
        return self._docker(mount, ["python", "-c", _CONTAINER_TOOL_SCRIPT, encoded], timeout + 10)

    def run_evaluation(self, eval_root: Path, hidden_root: Path, timeout: int) -> dict:
        mounts = [
            "--mount",
            f"type=bind,source={eval_root.resolve()},target=/workspace,readonly",
            "--mount",
            f"type=bind,source={hidden_root.resolve()},target=/evaluator,readonly",
            "-e",
            "PYTHONPATH=/workspace",
        ]
        command = ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "/evaluator"]
        try:
            return self._docker(mounts, command, timeout + 10)
        except subprocess.TimeoutExpired:
            return {"returncode": 124, "stderr": "timed out", "timeout": True}

    # Backwards-compatible name used by older call sites.
    def evaluate_immutable(self, root: Path, evaluator_root: Path, timeout: int) -> dict:
        return self.run_evaluation(root, evaluator_root, timeout)

    @property
    def is_isolated(self) -> bool:
        return True


def get_executor(name: str = "local") -> WorkspaceExecutor:
    if name.lower() == "docker":
        return DockerWorkspaceExecutor()
    return LocalWorkspaceExecutor()
