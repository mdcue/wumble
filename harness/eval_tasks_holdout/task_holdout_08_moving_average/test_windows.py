from windows import moving_average

def test_windows():
    assert moving_average([2, 4, 6], 2) == [3.0, 5.0]
    assert moving_average([2, 4, 6], 1) == [2.0, 4.0, 6.0]
