from discount import final_price

def test_hidden():
    assert final_price(80, 100) == 0
    assert final_price(80, 150) == 0
    assert final_price(80, -10) == 80
    assert final_price(0, 25) == 0
