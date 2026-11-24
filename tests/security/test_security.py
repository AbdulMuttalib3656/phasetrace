from phasetrace.tools import execute_tool
import pytest
def test_disallowed_tool(tmp_path):
    with pytest.raises(ValueError): execute_tool(tmp_path,'shell',{})
