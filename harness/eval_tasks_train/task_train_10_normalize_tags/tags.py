def normalize_tags(tags):
    return sorted(set(t.lower() for t in tags if t))
