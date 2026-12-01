# mdplib

[![PyPI](https://img.shields.io/pypi/v/mdplib.svg)](https://pypi.org/project/mdplib/)
[![Python](https://img.shields.io/pypi/pyversions/mdplib.svg)](https://pypi.org/project/mdplib/)
[![DOI](https://zenodo.org/badge/1307713585.svg)](https://doi.org/10.5281/zenodo.23188772)

A Python library of algorithms for solving infinite-horizon, discounted **Markov Decision Processes (MDPs)**, with a performance-critical core written in C++ (via [pybind11](https://github.com/pybind/pybind11)).

Implements:

- **Value Iteration** (Jacobi and Gauss-Seidel variants)
- **Policy Iteration**
- **Q-Learning** and **SARSA** (model-free reinforcement learning)
- **Robust Value Iteration** (worst case over uncertain transition probabilities)

## Installation

```bash
pip install mdplib
```

Prebuilt wheels are published for Linux, Windows and macOS (Python 3.10-3.14), so this does **not** require a C++ compiler on your machine. If your platform/Python version has no matching wheel, pip falls back to building from source, which does require a C++17 compiler (the extension is compiled at install time):

```bash
git clone https://github.com/LuccaGiannelli/mdplib.git
cd mdplib
pip install .
```

## Basic usage

```python
from mdp import MDP

S = [0, 1, 2]   # states
A = [0, 1, 2]   # actions

def Pt(sn, a, sn1):
    # returns P(sn1 | sn, a)
    ...

def rt(sn, a, sn1):
    # returns the reward
    ...

problem = MDP(S, A, Pt, rt)

# Value Iteration
problem.VI(gamma=0.9, tol=1e-6)
problem.print_results()

# Policy Iteration
problem.PI(gamma=0.9, tol=1e-6)
problem.print_results()
```

See [`examples/basic_example.py`](examples/basic_example.py) for a complete example (a machine maintenance problem).

## Available algorithms

| Method | Description |
|--------|-------------|
| `VI`   | Value Iteration (Jacobi) |
| `VIGS` | Value Iteration with Gauss-Seidel |
| `PI`   | Policy Iteration |
| `QLearning` | Q-Learning (off-policy TD control) |
| `SARSA`     | SARSA (on-policy TD control) |
| `RVI`       | Robust Value Iteration (worst-case transition probabilities) |
| `robust_policy_evaluation` | Worst-case value of a fixed policy |

## Robust MDPs

When the transition probabilities are estimated from data they may be wrong. `RVI` finds the policy with the best value in the worst case, when the probabilities of each `(s, a)` can move inside an uncertainty set around the nominal ones:

| `uncertainty` | Uncertainty set |
|---------------|-----------------|
| `'l1'`        | `sum(abs(p - p0)) <= radius` |
| `'interval'`  | `abs(p - p0) <= radius` for each next state |

With `radius=0`, `RVI` gives the same result as `VI`. `robust_policy_evaluation` returns the worst-case value of any policy, so the VI and RVI policies can be compared:

```python
problem.RVI(gamma=0.9, tol=1e-6, uncertainty='l1', radius=0.2)
problem.print_results()

problem.VI(gamma=0.9, tol=1e-6)
v_vi = problem.robust_policy_evaluation(problem.policy, 0.9, 1e-6, uncertainty='l1', radius=0.2)
```

See [`examples/robust_example.py`](examples/robust_example.py).

## Common parameters

| Parameter | Description |
|-----------|-------------|
| `gamma`     | Discount factor (0 ≤ γ < 1) |
| `tol`       | Convergence tolerance |
| `max_iter`  | Maximum number of iterations |
| `v0`        | Initial value vector (optional) |
| `verbose`   | Print progress on completion |
| `norm_type` | 0 = relative sup norm, 1 = sup norm, 2 = euclidean norm |
| `epsilon`   | Final epsilon for the epsilon-greedy policy (Q-Learning / SARSA) |
| `alpha`     | Learning rate (Q-Learning / SARSA) |
| `uncertainty` | `'l1'` or `'interval'` (RVI) |
| `radius`    | Size of the uncertainty set (RVI) |

## How it works

You define the state space `S`, action space `A`, a transition probability function `Pt(sn, a, sn1)`, and a reward function `rt(sn, a, sn1)`. The constructor enumerates all feasible transitions into a CSV (`sn,a,sn1,prob,reward`) and loads it into a NumPy array; the algorithms then hand that array to the C++ core, which does the inner loops with direct memory access for performance.

After solving, results are available as:

| Attribute | Description |
|-----------|-------------|
| `value`        | optimal value for each state |
| `policy`       | optimal action for each state |
| `time`         | execution time (seconds) |
| `n_iterations` | number of iterations to convergence |

## Adding a new algorithm

1. Create `mdp/algorithms/new_algo.py` with a function `def NewAlgo(self, ...):`
2. Import it in `mdp/algorithms/__init__.py`
3. Attach it to the class in `mdp/core.py`: `NewAlgo = NewAlgo`

## Tests

```bash
pip install pytest scipy
pytest tests/
```

## License

[MIT](LICENSE)
