from chunking import chunks

def test_hidden():
    assert chunks([1, 2], 0) == []
    assert chunks([1, 2], -1) == []
    assert chunks([], 3) == []
    assert chunks([5], 1) == [[5]]
