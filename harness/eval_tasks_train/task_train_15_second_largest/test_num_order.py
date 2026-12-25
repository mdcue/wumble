from num_order import second_largest

def test_second():
    assert second_largest([5, 1, 9, 9]) == 5
    assert second_largest([2]) is None
    assert second_largest([]) is None
