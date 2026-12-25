from discount import final_price

def test_discount():
    assert final_price(80, 25) == 60
    assert final_price(80, 50) == 40
    assert final_price(80, 0) == 80
