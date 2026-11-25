import pytest

from duration import parse_duration


def test_hidden_subsets():
    assert parse_duration('2h') == 7200
    assert parse_duration('10s') == 10
    assert parse_duration('1h5s') == 3605


@pytest.mark.parametrize('bad', ['', 'h', '5m1h', '1h30mjunk', '1.5h'])
def test_hidden_rejects(bad):
    with pytest.raises(ValueError):
        parse_duration(bad)
