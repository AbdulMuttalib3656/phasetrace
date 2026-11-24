import shutil
import subprocess

import pytest

from phasetrace.config import ROOT


def test_env_files_are_gitignored():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in ignored and ".env.*" in ignored


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_env_file_is_not_tracked():
    result = subprocess.run(
        ["git", "ls-files", "--error-unmatch", ".env"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if "not a git repository" in result.stderr:
        pytest.skip("not running inside a git checkout")
    assert result.returncode != 0, ".env must never be committed"
