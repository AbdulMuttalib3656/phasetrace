from api_helper import status_for_code
def test_status():
    assert status_for_code(200)=="ok"
    assert status_for_code(404)=="not_found"
    assert status_for_code(418)=="unknown"
