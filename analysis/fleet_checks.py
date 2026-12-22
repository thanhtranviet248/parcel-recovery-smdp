"""Tests of the fleet code and of the price result. Usage: python analysis/fleet_checks.py results/fleet"""
import json, sys
import numpy as np
from fleet import *
import single_parcel as sp

rng = np.random.default_rng(7)
out = {}
# 1. solver agrees with the earlier single-parcel solver
w = duration_world()
out['solver_diff'] = max(float(np.abs(solve(w, l)[0].min(-1) - sp.solve(*w.plan, w.h, w.cR, w.cD, w.B, l)[0]).max()) for l in (0, .5, 1, 3))
# 2. LP bound = Lagrangian dual, steady and surge; evaluate() reproduces the optimal cost
g = np.linspace(0, 8, 16001)
for name, w in {'duration': duration_world(), 'types': types_world()}.items():
    for C in (10, 40, 70):
        b, lam, _ = bound(w, [100.], C)
        dual = (100 * solve(w, g)[:, 0, 0].min(-1) - g * C).max()
        mu = demand(100, True)
        bs, ls, _ = bound(w, mu, C)
        Q = solve_periodic(w, ls)
        out[f'{name} C={C}'] = dict(steady=round(b, 4), dual_gap=round(b - dual, 5), price=round(float(lam[0]), 3), surge=round(bs, 4),
                                   surge_dual_gap=round(bs - float((mu * Q[:, 0, 0].min(-1)).mean() - C * ls.mean()), 6),
                                   surge_price_range=[round(float(ls.min()), 3), round(float(ls.max()), 3)])
w = duration_world(); Q = solve(w, .3)[0]
c, r = evaluate(w, np.eye(4)[Q.argmin(-1)][None])
out['evaluate_diff'] = float(abs(c[0] + .3 * r[0] - Q[0, 0].min()))
# 3. simulator with unlimited capacity against the exact cost
for name, w in {'duration': duration_world(), 'types': types_world()}.items():
    V = solve(w, 0)[0, 0, 0].min()
    x = np.array([simulate(w, naive_table(w, 'total' if w.keep else 'since'), 10**9, [100.], s)[0] for s in range(20)])
    out[f'sim z {name}'] = round(float((x.mean() - V) / (x.std(ddof=1) / 20 ** .5)), 2)
# 4. does the reattempt region shrink as the price rises? Arbitrary chances (no monotonicity), then hidden types
lam = np.linspace(0, 6, 121)
def grows(w):
    Q = solve(w, lam)
    d = Q[..., R] - np.delete(Q, R, -1).min(-1)                  # <= 0: reattempt optimal
    lost = np.logical_or.accumulate(d > 1e-9, 0)
    return bool((lost & (d < -1e-9))[:, :-1].any())
bad = [0, 0]
for _ in range(20000):
    N, A = rng.integers(1, 5), rng.integers(2, 10)
    k = dict(h=rng.uniform(0, 1.5), cR=rng.uniform(.01, 2), cD=rng.uniform(0, 6), B=rng.uniform(1, 15))
    x = tuple(rng.beta(*rng.uniform(.2, 3, 2), (N + 1, A + 1)).clip(1e-3, 1) for _ in range(3))
    bad[0] += grows(World([(1., *x)], x, False, **k))
    lo = rng.uniform(0, 1, 3); hi = rng.uniform(lo, 1)
    bad[1] += grows(types_world(rng.uniform(.02, .98), *np.ravel(np.c_[hi, lo]).clip(.001, .999), **k, N=N, A=A + 10))
out['reattempt region grows with price (duration, arbitrary chances)'], out['same (hidden types)'] = bad
json.dump(out, open(sys.argv[1] + '/checks.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
