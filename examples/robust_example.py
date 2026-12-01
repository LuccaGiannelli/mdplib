from mdp import MDP

#******************************************************************
# Example: robust machine replacement problem
#
# States: degradation level [0, 1, 2, ..., 9]
#   0 = new machine,  9 = broken machine
#
# Actions:
#   0 = do nothing          (degrades by 1 with prob 0.6)
#   1 = light maintenance   (reduces degradation by 1, but breaks
#                            the machine with prob 0.15)
#   2 = replace the machine (goes back to 0)
#
# The probabilities were estimated and may be wrong. We compare the
# nominal policy (VI) with the robust policy (RVI) in the worst case.
#******************************************************************

S = list(range(10))
A = [0, 1, 2]

def Pt(sn, a, sn1):
    if sn == 9:
        return 1.0 if sn1 == 0 else 0.0
    if a == 0:
        nxt = {min(sn + 1, 9): 0.6, sn: 0.4}
    elif a == 1:
        nxt = {max(sn - 1, 0): 0.85, 9: 0.15}
    else:
        nxt = {0: 1.0}
    return nxt.get(sn1, 0.0)

def rt(sn, a, sn1):
    if sn == 9: return -30.0
    return -0.8 * sn - [0, 2, 8][a]

problem = MDP(S, A, Pt, rt, transition_file="MTrans_replacement.csv")

gamma  = 0.9
radius = 0.2

print("========== Value Iteration ==========")
problem.VI(gamma=gamma, tol=1e-6, verbose=False)
problem.print_results()
policy_vi = problem.policy[:]

print("========== Robust Value Iteration (l1) ==========")
problem.RVI(gamma=gamma, tol=1e-6, uncertainty='l1', radius=radius, verbose=False)
problem.print_results()
policy_rvi = problem.policy[:]

# worst-case value of each policy
v_vi  = problem.robust_policy_evaluation(policy_vi,  gamma, 1e-6, uncertainty='l1', radius=radius)
v_rvi = problem.robust_policy_evaluation(policy_rvi, gamma, 1e-6, uncertainty='l1', radius=radius)

print("Worst-case value:")
for i in range(len(S)):
    print('s:', S[i], ' - VI policy:', round(v_vi[i], 3), ' - RVI policy:', round(v_rvi[i], 3))
