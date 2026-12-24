from scoring import normalize_score

def test_normalize_score():
    assert normalize_score(50) == 50
    assert normalize_score(None) == 0
    assert normalize_score(-10, 0, 100) == 0
    assert normalize_score(140, 0, 100) == 100
