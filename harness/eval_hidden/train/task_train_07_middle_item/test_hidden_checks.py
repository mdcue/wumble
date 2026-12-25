from sequences import middle_item

def test_hidden():
    assert middle_item([]) is None
    assert middle_item([7, 8]) == 8
    assert middle_item([-9, -4, 0, 3, 8]) == 0
