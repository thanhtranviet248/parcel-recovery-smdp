"""Checks of route_exact.py. Usage: python -X utf8 analysis/route_checks.py results/route [SEED]   (seed of the simulation)"""
import json, sys, time
import numpy as np
from route_exact import *

out, t0 = {}, time.time()
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
pr = make(TRIANGLE, .2, (.6, .6, .6), 2)
out['zone states, pairs'] = [pr.shape[0], len(pr.z[0].cost)]
out['rows sum to 1'] = float(max(abs(z.P.sum(1) - 1).max() for z in pr.z))
g, V, pol = pr.optimal(); print('optimal', g, time.time() - t0, flush=True)
out['optimal vs evaluation of its policy'] = abs(pr.value(pol)[0] - g)
out['LP bound below optimum'] = bool(pr.bound()[0] <= g + 1e-9)
# no tour cost, no binding capacity: parcels are independent -> single-parcel recursion written separately
free = make(TRIANGLE, 0., (.3, .6, .9), 9)
p, q, u = chances(.30, .05, .6, .45, .30, .75, .45, .45, .8, .8, 2, 3)
def one(g_, n, a):
    if g_ == 3: return 6.
    x = [(1 - p[n, a]) * (.6 + one(g_ + 1, n, a + 1)), 1.8 + (1 - u[n, a]) * 6, 6.]
    if n < 2: x.append(1 + (1 - q[n, a]) * (.6 + one(g_ + 1, n + 1, 0)))
    return min(x)
out['independent parcels: difference'] = abs(free.optimal()[0] - 1.8 * one(0, 0, 0))
# parcel-by-parcel simulation of the optimal policy, tour length by explicit search
rng = np.random.default_rng(seed)
xy = np.array(TRIANGLE)
def day_tour(zs):
    return min((sum(np.hypot(*(a - b)) for a, b in zip([np.zeros(2), *[xy[i] for i in o]], [*[xy[i] for i in o], np.zeros(2)])) for o in permutations(zs))) if zs else 0.
out['share of states with reattempts'] = float(np.mean(sum(pr.z[z].k[pol[..., z]] for z in range(3)) > 0))
res = []
for rep in range(20):
    live, tot, T = [], 0., 6000                                 # parcel = [zone, total age, n, a]
    for t in range(T + 30):
        live += [[z, 0, 0, 0] for z in range(3) if rng.random() < .6]
        idx = []
        for z in range(3):
            st = [0] * 3
            for x in live:
                if x[0] == z: st[x[1]] = pr.z[z].slots[x[1]].index((x[2], x[3])) + 1
            idx.append(pr.z[z].states.index(tuple(st)))
        act = [pr.z[z].acts[pol[tuple(idx)][z]] for z in range(3)]
        c, zs, nxt, stops = 0., set(), [], 0
        for z, g_, n, a in live:
            x = act[z][g_]
            if x == 2:
                d = rng.random() < u[n, a]
                c += min((1.8 + 6 * (not d)), 99) if 1.8 + (1 - u[n, a]) * 6 < 6 else 6.
                continue
            ok = rng.random() < (q if x else p)[n, a]
            if x: c += 1; zs.add(z); stops += 1
            if not ok:
                c += .6
                if g_ == 2: c += 6
                else: nxt.append([z, g_ + 1, n + 1, 0] if x else [z, g_ + 1, n, a + 1])
        assert stops <= 2
        live = nxt
        if t >= 30: tot += c + .2 * day_tour(sorted(zs))
    res.append(tot / T)
out['simulation z'] = round(float((np.mean(res) - g) / (np.std(res, ddof=1) / 20 ** .5)), 2)
out = {k: v if isinstance(v, (bool, list)) else float(v) for k, v in out.items()}
json.dump(out, open(f'{sys.argv[1]}/checks_{seed}.json', 'w'), indent=1)
print(json.dumps(out, indent=1), time.time() - t0)
