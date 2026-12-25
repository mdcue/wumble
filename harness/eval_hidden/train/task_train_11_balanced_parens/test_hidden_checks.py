from brackets import has_balanced_parens

def test_hidden():
    assert has_balanced_parens('') is True
    assert has_balanced_parens('())') is False
    assert has_balanced_parens('(()())(x)') is True
