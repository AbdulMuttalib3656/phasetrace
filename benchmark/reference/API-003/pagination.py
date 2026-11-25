import math


def paginate(items, page, per_page):
    if page < 1 or per_page < 1:
        raise ValueError('page and per_page must be >= 1')
    start = (page - 1) * per_page
    pages = math.ceil(len(items) / per_page)
    return {
        'items': items[start:start + per_page],
        'page': page,
        'pages': pages,
        'has_next': page < pages,
    }
