from aggregate import total
def test_missing_values_are_ignored():
    assert total([1,None,2]) == 3
def test_empty_values():
    assert total([]) == 0
