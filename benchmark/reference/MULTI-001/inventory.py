from pricing import apply_discount, apply_tax


def order_total(items, discount_percent=0):
    subtotal = sum(price * qty for price, qty in items)
    return round(apply_tax(apply_discount(subtotal, discount_percent)), 2)
