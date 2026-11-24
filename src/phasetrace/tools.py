"""Workspace tools available to agents.

Every tool is confined to a single task workspace. Code is never executed inside
the PHASETRACE server process: tests and commands run in a separate Python
subprocess with a scrubbed environment (no API keys or server secrets) and a
hard timeout. Docker execution (see ``execution.py``) adds OS-level isolation.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ALLOWED = {"list_files", "read_file", "write_file", "run_tests", "run_command"}
BLOCKED = {
    "rm",
    "rmdir",
    "del",
    "format",
    "shutdown",
    "reboot",
    "mkfs",
    "diskpart",
    "sudo",
    "curl",
    "wget",
    "powershell",
    "pwsh",
    "cmd",
    "bash",
    "sh",
}
SHELL_METACHARACTERS = set(";&|`$<>\n\r")
IGNORED_DIRS = {"__pycache__", ".pytest_cache"}
MAX_OUTPUT_CHARS = 12_000
MAX_READ_CHARS = 20_000
MAX_WRITE_BYTES = 200_000

# Environment variables a sandboxed subprocess may inherit. Everything else
# (API keys, cloud credentials, PHASETRACE_* settings) is withheld.
_ENV_ALLOWLIST = {
    "PATH",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "LANG",
    "LC_ALL",
}


def sandbox_env(root: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() in _ENV_ALLOWLIST}
    env.update(
        {
            "PYTHONPATH": str(root),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        }
    )
    return env


def safe_path(root: Path, relative: str) -> Path:
    base = root.resolve()
    target = (base / relative).resolve()
    if target != base and base not in target.parents:
        raise PermissionError("path escapes workspace")
    return target


def pytest_command(*targets: str) -> list[str]:
    return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *targets]


def parse_pytest_counts(output: str) -> tuple[int, int]:
    """Return (passed, failed+errors) from a pytest summary line."""

    def grab(label: str) -> int:
        return sum(int(n) for n in re.findall(rf"(\d+) {label}", output))

    return grab("passed"), grab("failed") + grab("errors?")


def run_sandboxed(cmd: list[str], cwd: Path, timeout: int) -> dict:
    """Run ``cmd`` in ``cwd`` with a scrubbed environment; never raises on timeout."""
    started = time.perf_counter()
    try:
        cp = subprocess.run(
            cmd,
            cwd=cwd,
            env=sandbox_env(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        result = {
            "returncode": cp.returncode,
            "stdout": cp.stdout[-MAX_OUTPUT_CHARS:],
            "stderr": cp.stderr[-MAX_OUTPUT_CHARS:],
        }
    except subprocess.TimeoutExpired as exc:
        result = {
            "returncode": 124,
            "stdout": (exc.stdout or "")[-MAX_OUTPUT_CHARS:] if isinstance(exc.stdout, str) else "",
            "stderr": f"timed out after {timeout}s",
            "timeout": True,
        }
    result["latency_ms"] = (time.perf_counter() - started) * 1000
    return result


def validate_command(command: str) -> list[str]:
    if not command:
        raise PermissionError("empty command")
    if any(ch in SHELL_METACHARACTERS for ch in command) or ".." in command:
        raise PermissionError("command rejected by benchmark policy")
    argv = shlex.split(command, posix=os.name != "nt")
    if not argv or Path(argv[0]).name.lower().removesuffix(".exe") in BLOCKED:
        raise PermissionError("command rejected by benchmark policy")
    if argv[0] in {"python", "python3", "py"}:
        argv[0] = sys.executable
    return argv


def execute_tool(root: Path, name: str, args: dict, timeout: int = 20) -> dict:
    if name not in ALLOWED:
        raise ValueError(f"tool not allowed: {name}")
    args = args or {}

    if name == "list_files":
        files = sorted(
            str(p.relative_to(root)).replace("\\", "/")
            for p in root.rglob("*")
            if p.is_file() and not IGNORED_DIRS.intersection(p.relative_to(root).parts)
        )
        return {"files": files[:200], "returncode": 0}

    if name == "read_file":
        path = safe_path(root, str(args["path"]))
        return {
            "content": path.read_text(encoding="utf-8", errors="replace")[:MAX_READ_CHARS],
            "returncode": 0,
        }

    if name == "write_file":
        content = str(args.get("content", ""))
        if len(content.encode("utf-8")) > MAX_WRITE_BYTES:
            raise PermissionError("file content exceeds the workspace write limit")
        path = safe_path(root, str(args["path"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return {
            "written": str(path.relative_to(root.resolve())).replace("\\", "/"),
            "returncode": 0,
        }

    if name == "run_tests":
        return run_sandboxed(pytest_command(), root, timeout)

    argv = validate_command(str(args.get("command", "")).strip())
    return run_sandboxed(argv, root, timeout)
