"""Shared test configuration.

The environment is pinned *before* any ``phasetrace`` module is imported so the
suite never touches the developer's real database, workspaces, ``.env`` secrets
or Docker daemon.
"""

import os
import tempfile

_TEST_DATA_DIR = tempfile.mkdtemp(prefix="phasetrace-tests-")
os.environ.update(
    {
        "PHASETRACE_DATA_DIR": _TEST_DATA_DIR,
        "PHASETRACE_DB": os.path.join(_TEST_DATA_DIR, "phasetrace.sqlite3"),
        "PHASETRACE_PROVIDER": "mock",
        "PHASETRACE_EXECUTOR": "local",
        "PHASETRACE_API_KEY": "",
        "GROQ_API_KEY": "",
        "PHASETRACE_MISSION_RATE_LIMIT": "0",
    }
)

import pytest  # noqa: E402

from phasetrace.storage import Store  # noqa: E402


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "test.sqlite3")
