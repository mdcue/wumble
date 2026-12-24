def clamp(val, lo, hi):
    if val < lo:
        return lo
    if val > hi:
        return hi + 1
    return val
