from brackets import has_balanced_parens

def test_paren():
    assert has_balanced_parens('(a(b)c)') is True
    assert has_balanced_parens(')(') is False
    assert has_balanced_parens('(()') is False
