from space_clean import collapse_spaces

def test_hidden():
    assert collapse_spaces('\n\tx\r\ny\t') == 'x y'
    assert collapse_spaces('single') == 'single'
    assert collapse_spaces('') == ''
