def clean(values):
    out = []
    for value in values:
        text = value.strip().replace(",", "")
        if text:
            out.append(int(text))
    return out
