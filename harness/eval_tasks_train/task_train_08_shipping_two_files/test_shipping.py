from pricing import base_cost
from shipping import shipping_fee

def test_costs():
    assert base_cost(10) == 25.0
    assert shipping_fee(10) == 26.5
    assert base_cost(0) == 5.0
