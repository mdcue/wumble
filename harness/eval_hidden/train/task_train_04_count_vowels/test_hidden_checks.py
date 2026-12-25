from text_stats import count_vowels

def test_hidden():
    assert count_vowels('Rhythm') == 0
    assert count_vowels('MIXED vowels 123!') == 4
    assert count_vowels('éàü') == 0
