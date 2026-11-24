import os
import sys

import pytest

from phasetrace.tools import execute_tool, parse_pytest_counts, sandbox_env


def test_sandbox_environment_withholds_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret")
    monkeypatch.setenv("PHASETRACE_API_KEY", "server-secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    env = sandbox_env(tmp_path)
    assert not {"GROQ_API_KEY", "PHASETRACE_API_KEY", "AWS_SECRET_ACCESS_KEY"} & set(env)
    assert env["PYTHONPATH"] == str(tmp_path)


def test_agent_tests_cannot_read_server_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret")
    (tmp_path / "test_leak.py").write_text(
        "import os\ndef test_leak():\n    assert os.environ.get('GROQ_API_KEY') is None\n"
    )
    assert execute_tool(tmp_path, "run_tests", {})["returncode"] == 0


def test_agent_code_runs_out_of_process(tmp_path):
    (tmp_path / "test_pid.py").write_text(
        f"import os\ndef test_pid():\n    assert os.getpid() != {os.getpid()}\n"
    )
    assert execute_tool(tmp_path, "run_tests", {})["returncode"] == 0
    assert "test_pid" not in sys.modules


def test_conftest_in_workspace_does_not_affect_server(tmp_path):
    (tmp_path / "conftest.py").write_text("import builtins\nbuiltins.PWNED = True\n")
    (tmp_path / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    execute_tool(tmp_path, "run_tests", {})
    import builtins

    assert not hasattr(builtins, "PWNED")


def test_test_timeout_is_enforced(tmp_path):
    (tmp_path / "test_slow.py").write_text("import time\ndef test_slow():\n    time.sleep(30)\n")
    result = execute_tool(tmp_path, "run_tests", {}, timeout=3)
    assert result["returncode"] == 124 and result.get("timeout")


@pytest.mark.parametrize(
    "command",
    [
        "python -c 1; rm -rf /",
        "echo hi && whoami",
        "cat $(ls)",
        "python x.py > out",
        "bash -c ls",
        "rm -rf .",
    ],
)
def test_shell_injection_rejected(tmp_path, command):
    with pytest.raises(PermissionError):
        execute_tool(tmp_path, "run_command", {"command": command})


def test_oversized_writes_rejected(tmp_path):
    with pytest.raises(PermissionError):
        execute_tool(tmp_path, "write_file", {"path": "big.py", "content": "x" * 300_000})


def test_pytest_counts_are_parsed():
    assert parse_pytest_counts("3 passed, 2 failed, 1 error in 0.1s") == (3, 3)
    assert parse_pytest_counts("5 passed in 0.2s") == (5, 0)
