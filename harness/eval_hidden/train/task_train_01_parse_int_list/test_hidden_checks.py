from parser import parse_int_list

def test_hidden():
    assert parse_int_list(' -10 ,\t 0 ,  42 ') == [-10, 0, 42]
    assert parse_int_list('  ,  ') == []
    assert parse_int_list('7') == [7]
