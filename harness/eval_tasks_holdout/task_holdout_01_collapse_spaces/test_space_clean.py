from space_clean import collapse_spaces

def test_spaces():
    assert collapse_spaces('  a   b  ') == 'a b'
    assert collapse_spaces('a\t\n b') == 'a b'
    assert collapse_spaces('   ') == ''
