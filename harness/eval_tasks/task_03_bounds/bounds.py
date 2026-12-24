def first_or_default(items, default=None):
    if len(items) > 0:
        return items[1]
    return default
