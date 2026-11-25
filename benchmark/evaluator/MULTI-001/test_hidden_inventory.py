from inventory import order_total


def test_hidden_rounding_to_cents():
    assert order_total([(0.1, 3)]) == 0.32


def test_hidden_discount_percent_not_amount():
    assert order_total([(200.0, 1)], discount_percent=25) == 162.0


def test_hidden_empty_order():
    assert order_total([]) == 0
