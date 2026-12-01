import time
from mdp._core import _mdp_core


UNCERTAINTY = {'l1': 0, 'interval': 1}


def check_inputs(self, uncertainty, radius, tol=1e-6):
    """Checks the arguments and if every (s,a) of the transition matrix sums to 1."""
    if uncertainty not in UNCERTAINTY:
        raise ValueError("uncertainty must be 'l1' or 'interval'")
    if radius < 0:
        raise ValueError("radius must be >= 0")

    mt = self.transition_matrix
    for actions in self.transition_index:
        for start, end in actions:
            total = mt[start:end, 3].sum()
            if abs(total - 1.0) > tol:
                raise ValueError(f"P(.|s={int(mt[start,0])}, a={int(mt[start,1])}) sums to {total}, not 1")


#******************************************************************
# Robust Value Iteration
#******************************************************************

def RVI(self, gamma, tol, uncertainty='l1', radius=0.1, v0=None, max_iter=1000, verbose=True, norm_type=0):
    """
    Robust Value Iteration (Jacobi).

    Same as VI, but for each (s,a) the expected value is computed with the
    worst distribution inside the uncertainty set around the nominal
    probabilities. With radius = 0 it is the same as VI. Inner loop in C++.

    Parameters
    ----------
    gamma : float
        Discount factor (0 <= gamma < 1).
    tol : float
        Convergence tolerance.
    uncertainty : str, optional
        'l1' (||p - p0||_1 <= radius) or 'interval' (|p - p0| <= radius). Default: 'l1'.
    radius : float, optional
        Size of the uncertainty set. Default: 0.1.
    v0 : list, optional
        Initial value vector. Default: zeros.
    max_iter : int, optional
        Maximum number of iterations. Default: 1000.
    verbose : bool, optional
        If True, prints the final result. Default: True.
    norm_type : int, optional
        0 = relative sup norm, 1 = sup norm, 2 = euclidean norm. Default: 0.

    Returns
    -------
    self
    """
    check_inputs(self, uncertainty, radius)
    start_time = time.time()

    dimS = len(self.S)
    if v0 is None:
        v0 = [0.0] * dimS

    result = _mdp_core.rvi_cpp(
        self.transition_matrix,
        self.transition_index,
        dimS,
        gamma,
        tol,
        v0,
        max_iter,
        norm_type,
        UNCERTAINTY[uncertainty],
        radius,
    )

    self.value        = list(result["value"])
    self.policy       = [self.A[i] for i in result["policy_idx"]]
    self.n_iterations = result["n_iter"]
    self.time         = time.time() - start_time

    if verbose:
        print(f'Time: {self.time:.4f}s | Iterations: {self.n_iterations}')
    return self


#******************************************************************
# Robust evaluation of a fixed policy
#******************************************************************

def robust_policy_evaluation(self, policy, gamma, tol, uncertainty='l1', radius=0.1, max_iter=1000, norm_type=0):
    """
    Worst-case value of a fixed policy.

    Used to compare policies, e.g. the policy from VI against the policy
    from RVI under the same uncertainty set. Inner loop in C++.

    Parameters
    ----------
    policy : list
        Action (element of A) for each state.
    gamma, tol, uncertainty, radius, max_iter, norm_type
        Same as RVI.

    Returns
    -------
    list
        Worst-case value of each state.
    """
    check_inputs(self, uncertainty, radius)

    policy_idx = [self.A.index(a) for a in policy]

    result = _mdp_core.robust_eval_cpp(
        self.transition_matrix,
        self.transition_index,
        len(self.S),
        policy_idx,
        gamma,
        tol,
        max_iter,
        norm_type,
        UNCERTAINTY[uncertainty],
        radius,
    )
    return list(result["value"])
