from bounds import first_or_default

def test_first_or_default():
    assert first_or_default([10, 20, 30]) == 10
    assert first_or_default([]) is None
