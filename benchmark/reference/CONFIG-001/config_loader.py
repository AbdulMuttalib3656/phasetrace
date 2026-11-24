def load_config(values):
    out = dict(values)
    out.setdefault('timeout', 30)
    return out
