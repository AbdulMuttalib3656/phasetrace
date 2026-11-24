from pathlib import Path
def test_no_env_file_in_repo(): assert not Path('.env').exists()
