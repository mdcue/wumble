from config import merge_config

def test_hidden():
    d = {'x': 1}
    o = {'x': None}
    out = merge_config(d, o)
    assert out == {'x': None} and d == {'x': 1} and o == {'x': None}
    assert merge_config({}, {}) == {}
