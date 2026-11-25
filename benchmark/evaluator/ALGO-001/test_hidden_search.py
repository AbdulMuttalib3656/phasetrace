from search import binary_search


def test_hidden_every_position():
    values = list(range(0, 40, 2))
    assert all(binary_search(values, v) == i for i, v in enumerate(values))


def test_hidden_empty_and_single():
    assert binary_search([], 1) == -1
    assert binary_search([5], 5) == 0
    assert binary_search([5], 6) == -1
