def normalize_score(score, min_val=0, max_val=100):
    if score is None:
        return None
    if score < min_val:
        return max_val
    if score > max_val:
        return max_val
    return score
