from word_count import count_word

def test_hidden():
    assert count_word(['A', 'a', 'AA'], '') == 0
    assert count_word([], 'x') == 0
    assert count_word(['Bird', 'bird', 'BIRDIE'], 'BIRD') == 2
