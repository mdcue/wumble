from pairs import find_pair_indices

def test_pairs():
    assert find_pair_indices([1, 4, 3, 2], 5) == (0, 1)
    assert find_pair_indices([3, 1, 4], 6) is None
    assert find_pair_indices([2, 7, 11], 4) is None
    assert find_pair_indices([], 1) is None
