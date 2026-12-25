from dedupe import unique_in_order

def test_unique():
    assert unique_in_order(['b', 'a', 'b', 'c', 'a']) == ['b', 'a', 'c']
    assert unique_in_order([]) == []
    assert unique_in_order([3, 1, 3, 2]) == [3, 1, 2]
