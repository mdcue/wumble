def parse_pairs(text):
    out = {}
    for seg in text.split(';'):
        if seg:
            k, v = seg.split('=')
            out[k] = v
    return out
