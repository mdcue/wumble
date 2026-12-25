from pages import page_slice

def test_hidden():
    assert page_slice([1, 2], 0, 2) == []
    assert page_slice([1, 2], 2, 0) == []
    assert page_slice([1, 2], -1, 2) == []
    assert page_slice([1, 2], 5, 2) == []
