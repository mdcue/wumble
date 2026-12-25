from header import clean_header
from rows import normalize_rows

def test_hidden():
    assert clean_header('  My  Col ') == 'my__col'
    assert normalize_rows([' A ', 'B'], [[1, 2], [3, 4]]) == [{'a': 1, 'b': 2}, {'a': 3, 'b': 4}]
    assert normalize_rows(['a'], []) == []
