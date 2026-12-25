from pages import page_slice

def test_pages():
    data = [0, 1, 2, 3, 4, 5, 6]
    assert page_slice(data, 1, 3) == [0, 1, 2]
    assert page_slice(data, 2, 3) == [3, 4, 5]
    assert page_slice(data, 3, 3) == [6]
