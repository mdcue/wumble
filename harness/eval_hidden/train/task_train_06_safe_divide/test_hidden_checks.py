from math_ops import safe_divide

def test_hidden():
    assert safe_divide(10, -2) == -5
    assert safe_divide(1, 0.5) == 2
    assert safe_divide(0, 3) == 0
