from tails import tail_slice

def test_tail():
    assert tail_slice([1, 2, 3], 2) == [2, 3]
    assert tail_slice([1, 2], 5) == [1, 2]
    assert tail_slice([1, 2], 0) == []
