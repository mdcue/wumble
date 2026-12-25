from kv import parse_pairs

def test_hidden():
    assert parse_pairs('k=1; k=2; ; z = a=b=c') == {'k': '2', 'z': 'a=b=c'}
    assert parse_pairs(' ;  ; ') == {}
