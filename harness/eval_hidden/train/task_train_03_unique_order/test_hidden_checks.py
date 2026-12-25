from dedupe import unique_in_order

def test_hidden():
    assert unique_in_order(['x', 'X', 'x']) == ['x', 'X']
    assert unique_in_order([-1, -2, -1, -3, -2]) == [-1, -2, -3]
    assert unique_in_order(['z', 'z', 'z']) == ['z']
