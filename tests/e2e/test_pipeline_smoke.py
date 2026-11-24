from phasetrace.cli import main


def test_init_command(tmp_path, monkeypatch):
    monkeypatch.setenv("PHASETRACE_DB", str(tmp_path / "x.sqlite3"))
    # settings are loaded at import time, so this verifies the command remains callable against configured settings.
    assert main(["init"]) == 0
