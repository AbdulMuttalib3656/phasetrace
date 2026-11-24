from phasetrace.execution import LocalWorkspaceExecutor


def test_local_executor_round_trip(tmp_path):
    (tmp_path / "x.txt").write_text("ok")
    assert LocalWorkspaceExecutor().execute(tmp_path, "list_files", {}, 5)["files"] == ["x.txt"]
