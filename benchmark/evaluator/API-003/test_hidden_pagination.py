import pytest

from pagination import paginate


def test_hidden_last_page_has_no_next():
    assert paginate(list(range(5)), 3, 2)['has_next'] is False


def test_hidden_empty_list():
    assert paginate([], 1, 10) == {'items': [], 'page': 1, 'pages': 0, 'has_next': False}


@pytest.mark.parametrize('page,per_page', [(0, 2), (1, 0), (-1, 5)])
def test_hidden_validation(page, per_page):
    with pytest.raises(ValueError):
        paginate([1, 2], page, per_page)
