TAX_RATE = 0.08


def apply_tax(amount):
    return amount * (1 + TAX_RATE)


def apply_discount(amount, percent):
    return amount * (1 - percent / 100)
