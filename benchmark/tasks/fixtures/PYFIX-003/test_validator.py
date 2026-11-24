from validator import validate_age
def test_validate_age():
    assert validate_age(18)
    assert not validate_age(17)
    assert not validate_age("18")
