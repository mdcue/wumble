from header import clean_header

def normalize_rows(headers, rows):
    return [dict(zip(headers, r)) for r in rows]
