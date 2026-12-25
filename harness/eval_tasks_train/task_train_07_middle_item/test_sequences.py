from sequences import middle_item

def test_mid():
    assert middle_item([10]) == 10
    assert middle_item([1, 2, 3]) == 2
    assert middle_item([1, 2, 3, 4]) == 3
