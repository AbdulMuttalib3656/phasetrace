def paginate(items, page, per_page):
    start = page * per_page
    chunk = items[start:start + per_page]
    pages = len(items) // per_page
    return {'items': chunk, 'page': page, 'pages': pages, 'has_next': page < pages}
