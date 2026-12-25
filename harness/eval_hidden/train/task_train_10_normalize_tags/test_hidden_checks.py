from tags import normalize_tags

def test_hidden():
    assert normalize_tags(['  ', 'Go', ' go', 'GO ', 'Rust']) == ['go', 'rust']
    assert normalize_tags(['X', 'Y', 'X']) == ['x', 'y']
