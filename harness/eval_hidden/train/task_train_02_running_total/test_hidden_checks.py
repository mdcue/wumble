from totals import running_total

def test_hidden():
    assert running_total([-2, 2, -5, 10]) == [-2, 0, -5, 5]
    assert running_total([1, 1, 1, 1]) == [1, 2, 3, 4]
