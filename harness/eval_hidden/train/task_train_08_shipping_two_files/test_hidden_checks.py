from pricing import base_cost
from shipping import shipping_fee

def test_hidden():
    assert shipping_fee(0) == 6.5
    assert base_cost(2.5) == 10.0
    assert shipping_fee(20) == 46.5
