import pytest
from mdp import MDP


#******************************************************************
# Small MDP shared between tests
# (same problem as basic_example.py)
#******************************************************************

@pytest.fixture(scope="session")
def mdp_inventory(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mtrans")
    transition_file = str(tmp / "MTrans_test.csv")

    S = [0, 1, 2]
    A = [0, 1, 2]

    # demand: 0 units with prob 0.3, 1 unit with prob 0.7
    # if demand > stock, the sale is lost and the stock stays at 0
    demand_prob = {0: 0.3, 1: 0.7}

    def Pt(sn, a, sn1):
        stock_after_order = min(sn + a, 2)
        prob = 0.0
        for demand, p in demand_prob.items():
            if max(stock_after_order - demand, 0) == sn1:
                prob += p
        return prob

    def rt(sn, a, sn1):
        # expected reward given the transition (sn, a) -> sn1
        stock_after_order = min(sn + a, 2)
        order_cost = a * 1
        total_prob = 0.0
        expected_shortage = 0.0
        for demand, p in demand_prob.items():
            if max(stock_after_order - demand, 0) == sn1:
                total_prob += p
                expected_shortage += p * max(0, demand - stock_after_order) * 3
        return -(order_cost + expected_shortage / total_prob)

    return MDP(S, A, Pt, rt, build_transition_file=True, transition_file=transition_file)
