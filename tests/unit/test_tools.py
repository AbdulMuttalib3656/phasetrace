import pytest

from phasetrace.tools import execute_tool, safe_path


def test_path_traversal_rejected(tmp_path):
    with pytest.raises(PermissionError):
        safe_path(tmp_path, "../secret")


def test_blocked_command_rejected(tmp_path):
    with pytest.raises(PermissionError):
        execute_tool(tmp_path, "run_command", {"command": "rm -rf x"})
