import pytest
from phasetrace.storage import Store
@pytest.fixture
def store(tmp_path): return Store(tmp_path/'test.sqlite3')
