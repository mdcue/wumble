def running_total(values):
    total = 0
    out = []
    for v in values:
        out.append(total)
        total += v
    return out
