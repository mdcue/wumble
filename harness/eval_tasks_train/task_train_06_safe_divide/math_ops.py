def safe_divide(a, b, default=None):
    if b < 1:
        return default
    return a / b
