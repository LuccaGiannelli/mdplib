import random

import numpy as np
import pytest

from mdp import MDP
from mdp._core import _mdp_core

linprog = pytest.importorskip("scipy.optimize").linprog

GAMMA = 0.9
TOL   = 1e-10


#******************************************************************
# Machine maintenance problem (same as examples/basic_example.py)
#******************************************************************

@pytest.fixture(scope="module")
def mdp_machine(tmp_path_factory):
    transition_file = str(tmp_path_factory.mktemp("mtrans") / "MTrans_machine.csv")

    S = list(range(10))
    A = [0, 1, 2]

    def Pt(sn, a, sn1):
        if sn == 9:
            return 1.0 if sn1 == 8 else 0.0
        pos = max(0, sn - [0,1,3][a])
        if sn1 == min(pos + 1, 9): return 0.7
        if sn1 == pos:              return 0.3
        return 0.0

    def rt(sn, a, sn1):
        if sn == 9: return -20.0
        return -1.0 + [0, -3, -7][a]

    return MDP(S, A, Pt, rt, transition_file=transition_file)


@pytest.fixture(params=["mdp_machine", "mdp_inventory"])
def model(request):
    return request.getfixturevalue(request.param)


def run_rvi(mdp, uncertainty, radius):
    mdp.RVI(gamma=GAMMA, tol=TOL, uncertainty=uncertainty, radius=radius,
            max_iter=10000, verbose=False, norm_type=1)
    return mdp.value[:], mdp.policy[:]


def lp_worst_case(p0, q, radius, uncertainty):
    # min q.p  s.t.  p in the uncertainty set, sum(p) = 1, p >= 0
    n = len(p0)
    if uncertainty == 'interval':
        bounds = [(max(0.0, p0[i] - radius), min(1.0, p0[i] + radius)) for i in range(n)]
        return linprog(q, A_eq=[[1.0] * n], b_eq=[1.0], bounds=bounds).fun

    # l1: variables [p, d] with d >= |p - p0| and sum(d) <= radius
    c = list(q) + [0.0] * n
    A_ub, b_ub = [], []
    for i in range(n):
        row = [0.0] * (2 * n); row[i] = 1.0;  row[n + i] = -1.0
        A_ub.append(row); b_ub.append(p0[i])
        row = [0.0] * (2 * n); row[i] = -1.0; row[n + i] = -1.0
        A_ub.append(row); b_ub.append(-p0[i])
    A_ub.append([0.0] * n + [1.0] * n); b_ub.append(radius)
    A_eq = [[1.0] * n + [0.0] * n]
    return linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=[(0, None)] * (2 * n)).fun


#******************************************************************
# RVI tests
#******************************************************************

def test_rvi_runs_without_error(mdp_inventory):
    mdp_inventory.RVI(gamma=0.9, tol=1e-6, verbose=False)
    assert len(mdp_inventory.value)  == len(mdp_inventory.S)
    assert len(mdp_inventory.policy) == len(mdp_inventory.S)
    for a in mdp_inventory.policy:
        assert a in mdp_inventory.A


@pytest.mark.parametrize("uncertainty", ["l1", "interval"])
def test_rvi_radius_zero_same_as_vi(model, uncertainty):
    model.VI(gamma=GAMMA, tol=TOL, max_iter=10000, verbose=False, norm_type=1)
    v_vi, policy_vi = model.value[:], model.policy[:]

    v_rvi, policy_rvi = run_rvi(model, uncertainty, 0.0)

    assert np.allclose(v_vi, v_rvi, atol=1e-8)
    assert policy_vi == policy_rvi


@pytest.mark.parametrize("uncertainty", ["l1", "interval"])
def test_worst_case_same_as_lp(uncertainty):
    # the greedy worst case in C++ must reach the same minimum as the LP
    worst = _mdp_core.worst_l1_cpp if uncertainty == 'l1' else _mdp_core.worst_interval_cpp
    rng = random.Random(0)

    for _ in range(500):
        n = rng.randint(2, 6)
        w = [rng.random() for _ in range(n)]
        p0 = [x / sum(w) for x in w]
        q = [rng.uniform(-10, 10) for _ in range(n)]
        radius = rng.uniform(0, 1)

        p = worst(p0, q, radius)

        assert abs(sum(p) - 1.0) < 1e-9
        assert min(p) >= -1e-12
        if uncertainty == 'l1':
            assert sum(abs(p[i] - p0[i]) for i in range(n)) <= radius + 1e-9
        else:
            assert max(abs(p[i] - p0[i]) for i in range(n)) <= radius + 1e-9

        value = sum(p[i] * q[i] for i in range(n))
        assert value == pytest.approx(lp_worst_case(p0, q, radius, uncertainty), abs=1e-7)


@pytest.mark.parametrize("uncertainty", ["l1", "interval"])
def test_rvi_robust_bellman(model, uncertainty):
    # v(s) = max_a min_p sum p (r + gamma v), with the min computed by the LP
    radius = 0.3
    v, _ = run_rvi(model, uncertainty, radius)

    mt = model.transition_matrix
    for actions in model.transition_index:
        sn = int(mt[actions[0][0], 0])
        best = -np.inf
        for start, end in actions:
            p0 = mt[start:end, 3]
            q  = mt[start:end, 4] + GAMMA * np.array([v[int(s1)] for s1 in mt[start:end, 2]])
            best = max(best, lp_worst_case(p0, q, radius, uncertainty))
        assert v[sn] == pytest.approx(best, abs=1e-6)


@pytest.mark.parametrize("uncertainty", ["l1", "interval"])
def test_rvi_more_radius_lower_value(model, uncertainty):
    v_old = None
    for radius in [0.0, 0.1, 0.2, 0.4, 0.8]:
        v, _ = run_rvi(model, uncertainty, radius)
        if v_old is not None:
            assert all(v[i] <= v_old[i] + 1e-8 for i in range(len(v)))
        v_old = v


#******************************************************************
# Robust policy evaluation tests
#******************************************************************

@pytest.mark.parametrize("uncertainty", ["l1", "interval"])
def test_robust_eval_of_rvi_policy(model, uncertainty):
    # evaluating the RVI policy in the worst case gives the RVI value
    radius = 0.3
    v_rvi, policy_rvi = run_rvi(model, uncertainty, radius)
    v_eval = model.robust_policy_evaluation(policy_rvi, GAMMA, TOL, uncertainty=uncertainty,
                                            radius=radius, max_iter=10000, norm_type=1)
    assert np.allclose(v_eval, v_rvi, atol=1e-8)


@pytest.mark.parametrize("uncertainty", ["l1", "interval"])
def test_vi_policy_not_better_in_worst_case(model, uncertainty):
    radius = 0.3
    v_rvi, _ = run_rvi(model, uncertainty, radius)

    model.VI(gamma=GAMMA, tol=TOL, max_iter=10000, verbose=False, norm_type=1)
    v_vi = model.robust_policy_evaluation(model.policy, GAMMA, TOL, uncertainty=uncertainty,
                                          radius=radius, max_iter=10000, norm_type=1)
    assert all(v_vi[i] <= v_rvi[i] + 1e-8 for i in range(len(v_rvi)))


#******************************************************************
# Invalid inputs
#******************************************************************

def test_rvi_invalid_inputs(mdp_machine):
    with pytest.raises(ValueError):
        mdp_machine.RVI(gamma=GAMMA, tol=TOL, uncertainty='abc', verbose=False)
    with pytest.raises(ValueError):
        mdp_machine.RVI(gamma=GAMMA, tol=TOL, radius=-0.1, verbose=False)


def test_rvi_probabilities_not_summing_to_one(tmp_path):
    # (s=0, a=0) sums to 0.5
    def Pt(sn, a, sn1):
        if sn == 0 and a == 0:
            return 0.5 if sn1 == 0 else 0.0
        return 0.5

    def rt(sn, a, sn1):
        return 1.0

    bad = MDP([0, 1], [0, 1], Pt, rt, transition_file=str(tmp_path / "MTrans_bad.csv"))
    with pytest.raises(ValueError):
        bad.RVI(gamma=GAMMA, tol=TOL, verbose=False)
