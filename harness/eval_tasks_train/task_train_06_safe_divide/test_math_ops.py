from math_ops import safe_divide

def test_div():
    assert safe_divide(10, 2) == 5
    assert safe_divide(5, 0, default=-1) == -1
    assert safe_divide(5, 0) is None
    assert safe_divide(-8, 2) == -4
    assert safe_divide(10, -2) == -5
