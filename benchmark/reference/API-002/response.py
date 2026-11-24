def public_response(record):
    return {k:v for k,v in record.items() if not k.startswith("_")}
