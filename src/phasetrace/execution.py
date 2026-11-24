from __future__ import annotations

import base64
import json
import subprocess
import time
from pathlib import Path

from .tools import execute_tool


class WorkspaceExecutor:
    def execute(self, root: Path, name: str, args: dict, timeout: int):
        raise NotImplementedError

    @property
    def is_isolated(self):
        return False


class LocalWorkspaceExecutor(WorkspaceExecutor):
    def execute(self, root, name, args, timeout):
        return execute_tool(root, name, args, timeout)


class DockerWorkspaceExecutor(WorkspaceExecutor):
    """Execute every agent tool inside a disposable container; the host only owns the mounted workspace."""

    image = "phasetrace-task:1.0"

    def _run(self, root: Path, script: str, payload: dict, timeout: int):
        start = time.perf_counter()
        data = base64.b64encode(json.dumps(payload).encode()).decode()
        cp = subprocess.run(
            [
                "docker",
                "run",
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
                "-v",
                f"{root.resolve()}:/workspace:rw",
                "-w",
                "/workspace",
                self.image,
                "python",
                "-c",
                script,
                data,
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out = cp.stdout[-20000:]
        try:
            result = json.loads(out)
        except json.JSONDecodeError:
            result = {"returncode": cp.returncode, "stdout": out, "stderr": cp.stderr[-12000:]}
        result.setdefault("returncode", cp.returncode)
        result["latency_ms"] = (time.perf_counter() - start) * 1000
        return result

    def execute(self, root: Path, name: str, args: dict, timeout: int):
        if name not in {"list_files", "read_file", "write_file", "run_tests", "run_command"}:
            raise ValueError(f"tool not allowed: {name}")
        script = r"""import base64,json,os,subprocess,sys
p=json.loads(base64.b64decode(sys.argv[1])); name=p['name']; a=p['args']; root='/workspace'
def safe(rel):
    q=os.path.realpath(os.path.join(root,rel));
    if not (q==root or q.startswith(root+os.sep)): raise PermissionError('path escapes workspace')
    return q
try:
    if name=='list_files': result={'files':[os.path.relpath(os.path.join(dp,f),root) for dp,_,fs in os.walk(root) for f in fs][:200], 'returncode':0}
    elif name=='read_file': result={'content':open(safe(a['path']),encoding='utf-8').read()[:20000], 'returncode':0}
    elif name=='write_file':
        q=safe(a['path']); os.makedirs(os.path.dirname(q),exist_ok=True); open(q,'w',encoding='utf-8').write(a.get('content','')); result={'written':a['path'],'returncode':0}
    else:
        cmd='python -m pytest -q' if name=='run_tests' else a.get('command','')
        first=cmd.strip().split()[0].lower() if cmd.strip() else ''
        if first in {'rm','rmdir','del','format','shutdown','reboot','mkfs','diskpart','sudo','curl','wget','powershell','cmd'} or '..' in cmd: raise PermissionError('command rejected by benchmark policy')
        cp=subprocess.run(cmd,shell=True,cwd=root,capture_output=True,text=True,timeout=int(p.get('timeout',20))); result={'returncode':cp.returncode,'stdout':cp.stdout[-12000:],'stderr':cp.stderr[-12000:]}
except Exception as e: result={'returncode':1,'error':type(e).__name__+': '+str(e)}
print(json.dumps(result))"""
        return self._run(
            root, script, {"name": name, "args": args, "timeout": timeout}, timeout + 5
        )

    def evaluate_immutable(self, root: Path, evaluator_root: Path, timeout: int):
        cp = subprocess.run(
            [
                "docker",
                "run",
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
                "--mount",
                f"type=bind,source={root.resolve()},target=/workspace,rw",
                "--mount",
                f"type=bind,source={evaluator_root.resolve()},target=/evaluator,readonly",
                "-e",
                "PYTHONPATH=/workspace",
                "-w",
                "/workspace",
                self.image,
                "python",
                "-m",
                "pytest",
                "-q",
                "/evaluator",
            ],
            capture_output=True,
            text=True,
            timeout=timeout + 5,
        )
        return {
            "returncode": cp.returncode,
            "stdout": cp.stdout[-12000:],
            "stderr": cp.stderr[-12000:],
        }

    @property
    def is_isolated(self):
        return True


def get_executor(name="local"):
    return DockerWorkspaceExecutor() if name.lower() == "docker" else LocalWorkspaceExecutor()
