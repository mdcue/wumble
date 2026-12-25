from config import merge_config

def test_merge():
    defaults = {'a': 1, 'b': 2}
    out = merge_config(defaults, {'b': 3, 'c': 4})
    assert out == {'a': 1, 'b': 3, 'c': 4}
    assert defaults == {'a': 1, 'b': 2}
