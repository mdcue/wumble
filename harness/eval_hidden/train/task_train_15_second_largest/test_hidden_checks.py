from num_order import second_largest

def test_hidden():
    assert second_largest([-5, -2, -5]) == -5
    assert second_largest([4, 4, 4]) is None
    assert second_largest([1.5, 2.5]) == 1.5
