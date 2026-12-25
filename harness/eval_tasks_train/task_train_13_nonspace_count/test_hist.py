from hist import nonspace_count

def test_count():
    assert nonspace_count('a b c') == 3
    assert nonspace_count(' \n\t') == 0
    assert nonspace_count('') == 0
