from format_words import first_word_upper

def test_hidden():
    assert first_word_upper('   \n\t  ') == ''
    assert first_word_upper('\tHello\nthere') == 'HELLO'
    assert first_word_upper('one-word') == 'ONE-WORD'
