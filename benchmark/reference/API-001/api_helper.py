def status_for_code(code):
    return {200:"ok", 404:"not_found", 500:"error"}.get(code,"unknown")
