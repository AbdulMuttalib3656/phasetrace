def validate_age(age):
    if not isinstance(age, int): return False
    return age >= 18
