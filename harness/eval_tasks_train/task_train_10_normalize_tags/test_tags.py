from tags import normalize_tags

def test_tags():
    assert normalize_tags([' Python ', 'python', 'AI', '']) == ['python', 'ai']
    assert normalize_tags([]) == []
    assert normalize_tags(['B', 'a']) == ['b', 'a']
