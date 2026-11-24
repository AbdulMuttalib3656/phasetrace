from __future__ import annotations

import subprocess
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
    "cmd",
}


def safe_path(root: Path, relative: str) -> Path:
    p = (root / relative).resolve()
    if root.resolve() not in p.parents and p != root.resolve():
        raise PermissionError("path escapes workspace")
    return p


def execute_tool(root: Path, name: str, args: dict, timeout=20):
    if name not in ALLOWED:
        raise ValueError(f"tool not allowed: {name}")
    if name == "list_files":
        return {"files": [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()][:200]}
    if name == "read_file":
        return {"content": safe_path(root, args["path"]).read_text()[:20000]}
    if name == "write_file":
        p = safe_path(root, args["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(args.get("content", ""))
        return {"written": str(p.relative_to(root))}
    cmd = args.get("command", "").strip()
    first = cmd.split()[0].lower() if cmd else ""
    if first in BLOCKED or ".." in cmd:
        raise PermissionError("command rejected by benchmark policy")
    if name == "run_tests":
        # Local development mode avoids a second interpreter startup. Docker
        # execution remains the isolated subprocess path.
        import contextlib
        import io
        import os
        import sys

        import pytest

        old_cwd = os.getcwd()
        out, err = io.StringIO(), io.StringIO()
        t = time.perf_counter()
        root_str = str(root.resolve())
        for mod_name, mod in list(sys.modules.items()):
            mod_file = getattr(mod, "__file__", None)
            if mod_name in {
                "solution",
                "pipeline",
                "validator",
                "parser",
                "api_helper",
                "response",
                "transform",
                "aggregate",
                "config_loader",
                "normalize",
            } or (mod_file and str(Path(mod_file).resolve()).startswith(root_str)):
                sys.modules.pop(mod_name, None)
        try:
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            os.chdir(root)
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = pytest.main(["-q"])
            return {
                "returncode": int(rc),
                "stdout": out.getvalue()[-12000:],
                "stderr": err.getvalue()[-12000:],
                "latency_ms": (time.perf_counter() - t) * 1000,
            }
        finally:
            os.chdir(old_cwd)
            try:
                sys.path.remove(root_str)
            except ValueError:
                pass
    t = time.perf_counter()
    cp = subprocess.run(cmd, shell=True, cwd=root, capture_output=True, text=True, timeout=timeout)
    return {
        "returncode": cp.returncode,
        "stdout": cp.stdout[-12000:],
        "stderr": cp.stderr[-12000:],
        "latency_ms": (time.perf_counter() - t) * 1000,
    }
