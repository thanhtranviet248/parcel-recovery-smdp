"""Does the price ordering hold with hidden types when the types are ordered the same way in all chances?
Usage: python ordering_ordered_types.py OUT.json J N W SECONDS"""
import json, sys, time
import numpy as np
from proof_checks import gap_types, worst, decode_types
out, J, N, W, sec = sys.argv[1], *map(int, sys.argv[2:6])
rng = np.random.default_rng([7, J, N, W]); T = np.linspace(1e-6, 6.3, 80)
def decode(x):                                 # B = 6; h and cD bounded, so the search cannot drift to extremes
    pi, p, q, u, *_ = decode_types(x, J)
    return pi, p, q, u, 6 / (1 + np.exp(1.5 - x[-3])), 6 / (1 + np.exp(-x[-2])), 6.
def f(x):
    pi, p, q, u, h, cD, B = decode(x)
    return worst(gap_types(pi, *(np.sort(v)[::-1].copy() for v in (p, q, u)), h, cD, B, T * B / 6, N, W)) / B
t, best, count, starts = time.time(), (-1, None), 0, 0
while time.time() - t < sec:
    x = rng.normal(0, 1.5, 4 * J + 3); s = f(x); starts += 1; step = 1.
    for k in range(1500):
        y = x + step * rng.normal(size=x.size) * (rng.random(x.size) < .3); v = f(y); count += 1
        if v > s: x, s, step = y, v, min(step * 1.3, 2)
        else: step = max(step * .98, .02)
    if s > best[0]: best = (s, x)
pi, p, q, u, h, cD, B = decode(best[1])
r = dict(types=J, reattempts=N, days=W, instances=count, starts=starts, worst_share_of_B=best[0], pi=pi.tolist(), p=np.sort(p)[::-1].tolist(), q=np.sort(q)[::-1].tolist(), u=np.sort(u)[::-1].tolist(), h=h, cD=cD, B=B)
json.dump(r, open(out, 'w'), indent=1); print({k: (np.round(v, 4).tolist() if not isinstance(v, int) else v) for k, v in r.items()})
