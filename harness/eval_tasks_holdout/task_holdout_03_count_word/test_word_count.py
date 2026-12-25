from word_count import count_word

def test_count():
    assert count_word(['Cat', 'cat', 'category'], 'cat') == 2
    assert count_word(['dog'], 'cat') == 0
