def normalize_text(value):
    import re
    return re.sub(r"\s+", " ", value).strip()
