from inventory import order_total


def test_total_without_discount():
    assert order_total([(10.0, 2)]) == 21.6


def test_discount_applies_before_tax():
    assert order_total([(50.0, 2)], discount_percent=10) == 97.2
