import pytest

from phasetrace.tools import execute_tool


def test_disallowed_tool(tmp_path):
    with pytest.raises(ValueError):
        execute_tool(tmp_path, "shell", {})
