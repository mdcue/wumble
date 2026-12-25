from parser import parse_int_list

def test_parse():
    assert parse_int_list('1, 2, 3') == [1, 2, 3]
    assert parse_int_list(' 10, -2 , 0 ') == [10, -2, 0]
    assert parse_int_list('') == []
    assert parse_int_list(' , 5 ,  ') == [5]
