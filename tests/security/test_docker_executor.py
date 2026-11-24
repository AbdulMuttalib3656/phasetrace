import pytest

from phasetrace.execution import DockerWorkspaceExecutor


def test_docker_executor_does_not_fallback_to_host(tmp_path, monkeypatch):
    ex = DockerWorkspaceExecutor()
    called = []

    def fake(*args, **kwargs):
        called.append(args[0])
        raise FileNotFoundError("docker unavailable")

    monkeypatch.setattr("subprocess.run", fake)
    with pytest.raises(FileNotFoundError):
        ex.execute(tmp_path, "list_files", {}, 5)
    assert not called or called[0][0] == "docker"
