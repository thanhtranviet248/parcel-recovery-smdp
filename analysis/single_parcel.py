"""Single-parcel model for the station-to-customer stage: exact solution.

State (n, a): n failed attempts, a days since the last event. Actions each day:
  W wait       (1-p[n,a]) * (h + V[n,a+1])
  R reattempt  cR + lam + (1-q[n,a]) * (h + V[n+1,0])     only if n < N
  D redirect   cD + (1-u[n,a]) * B                        uncollected parcels are returned
  B return     B
Probabilities stay constant from the last age in the arrays, so the solution is exact.
"""
import numpy as np

ACT = 'WRDB'


def solve(p, q, u, h, cR, cD, B, lam=0.0, policy=None):
    """p, q, u: arrays (N+1, A+1). Returns V, Q (N+1, A+1, 4) and actions.
    With `policy` (same shape, action codes) the policy is evaluated, not optimised."""
    N, A = p.shape[0] - 1, p.shape[1] - 1
    V, Q = np.zeros((N + 1, A + 1)), np.full((N + 1, A + 1, 4), np.inf)
    for n in range(N, -1, -1):
        if n < N:
            Q[n, :, 1] = cR + lam + (1 - q[n]) * (h + V[n + 1, 0])
        Q[n, :, 2] = cD + (1 - u[n]) * B
        Q[n, :, 3] = B
        for a in range(A, -1, -1):
            if a < A:
                Q[n, a, 0] = (1 - p[n, a]) * (h + V[n, a + 1])
            else:  # stationary tail
                forever = (1 - p[n, a]) * h / p[n, a] if p[n, a] > 0 else np.inf
                best = Q[n, a, 1:].min() if policy is None else (
                    np.inf if policy[n, a] == 0 else Q[n, a, policy[n, a]])
                Q[n, a, 0] = forever if forever <= best else (1 - p[n, a]) * (h + best)
            V[n, a] = Q[n, a].min() if policy is None else Q[n, a, policy[n, a]]
    return V, Q, Q.argmin(2)


def show(row):
    return ''.join(ACT[i] for i in row)


def gap(K, p, h):
    """g(a) > 0: waiting one day and then intervening beats intervening now."""
    nxt = np.append(K[1:], K[-1])
    return K - (1 - p) * (h + nxt)
