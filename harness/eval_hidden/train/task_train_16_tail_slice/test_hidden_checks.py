from tails import tail_slice

def test_hidden():
    assert tail_slice([1, 2], 0) == []
    assert tail_slice([1, 2], -3) == []
    assert tail_slice([], 3) == []
    assert tail_slice([9], 1) == [9]
