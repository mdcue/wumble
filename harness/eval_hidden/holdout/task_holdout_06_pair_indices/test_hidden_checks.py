from pairs import find_pair_indices

def test_hidden():
    assert find_pair_indices([2, 2, 2], 4) == (0, 1)
    assert find_pair_indices([-3, 1, 5], 2) == (0, 2)
    assert find_pair_indices([1, 2], 10) is None
