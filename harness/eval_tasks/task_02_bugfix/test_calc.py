from calc import clamp

def test_clamp():
    assert clamp(5, 0, 10) == 5
    assert clamp(15, 0, 10) == 10
    assert clamp(-2, 0, 10) == 0
