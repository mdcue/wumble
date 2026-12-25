from windows import moving_average

def test_hidden():
    assert moving_average([1, 2, 3], 3) == [2.0]
    assert moving_average([1, 2], 5) == []
    assert moving_average([1, 2], 0) == []
    assert moving_average([-2, 2], -1) == []
