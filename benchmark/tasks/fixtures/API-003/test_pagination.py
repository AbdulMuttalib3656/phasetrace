from pagination import paginate


def test_first_page():
    assert paginate(list(range(5)), 1, 2) == {'items': [0, 1], 'page': 1, 'pages': 3, 'has_next': True}


def test_last_partial_page():
    assert paginate(list(range(5)), 3, 2)['items'] == [4]
