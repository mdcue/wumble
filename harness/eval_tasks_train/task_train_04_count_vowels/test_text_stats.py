from text_stats import count_vowels

def test_vowels():
    assert count_vowels('AeIoU') == 5
    assert count_vowels('sky!') == 0
    assert count_vowels('') == 0
    assert count_vowels('Education') == 5
