from even_math import even_squares

def test_even():
    assert even_squares([1, 2, 3, 4]) == [4, 16]
    assert even_squares([0, -2, 5]) == [0, 4]
    assert even_squares([]) == []
