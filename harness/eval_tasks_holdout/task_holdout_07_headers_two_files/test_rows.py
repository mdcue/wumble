from header import clean_header
from rows import normalize_rows

def test_rows():
    assert clean_header(' Full Name ') == 'full_name'
    assert normalize_rows(['Age', 'Full Name'], [[30, 'Leo']]) == [{'age': 30, 'full_name': 'Leo'}]
