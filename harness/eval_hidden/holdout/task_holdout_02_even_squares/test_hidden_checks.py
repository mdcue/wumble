from even_math import even_squares

def test_hidden():
    assert even_squares([-6, -1, 2, 7, 8]) == [36, 4, 64]
    assert even_squares([1, 3, 5]) == []
