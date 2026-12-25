from format_words import first_word_upper

def test_first():
    assert first_word_upper('hello world') == 'HELLO'
    assert first_word_upper('  hello   world') == 'HELLO'
    assert first_word_upper('') == ''
