from kv import parse_pairs

def test_pairs():
    assert parse_pairs('a=1; b=2') == {'a': '1', 'b': '2'}
    assert parse_pairs(' url = a=b ; ; x = 2 ') == {'url': 'a=b', 'x': '2'}
    assert parse_pairs('') == {}
