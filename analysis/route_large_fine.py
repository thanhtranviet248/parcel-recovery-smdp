"""Finer price tuning of the tour-aware rules on the 12 learning problems (after the fact; see docs/large_route_design.md).

Two families of zone prices, same tuning paths (seed 1) and test paths (seed 2) as route_large_run.py:
 insert: fee a * insertion cost, price l per stop (a = 0 is the true-tour rule);  bound: fee a * fee of the bound, price of the bound + l.
A grid of both, then a local search from the best three points. Usage: python analysis/route_large_fine.py Z i
"""
import sys, json, time, os
import numpy as np
import route_large as r, route_large_run as rr
Z, i = int(sys.argv[1]), int(sys.argv[2]); t = time.time()
p = r.Problem(**r.draw(i, Z)[0]); old = json.load(open(f'results/route_large/rules/z{Z}_{i}.json')); bd = old['bound']
fee, price = np.array(bd['fee']), bd['price']; U = p.noise(128, 70, 1); seen = {}
def V(x):
    f, a, l = x
    return p.tab.solve(p.rho, a * (p.insert if f == 'insert' else fee), l + (price if f == 'bound' else 0))[1]
def cost(x):
    if x not in seen: seen[x] = p.run(V(x), U)[0].mean()
    return seen[x]
for a in (0, .15, .3, .45, .6, .8, 1, 1.3):
    for l in (0, .15, .3, .5, .75, 1, 1.5, 2.2, 3): cost(('insert', a, l))
for a in (.2, .4, .6, .8, 1, 1.2, 1.5):
    for l in (0, .15, .3, .6, 1, 1.5): cost(('bound', a, l))
for x in sorted(seen, key=seen.get)[:3]:
    da, dl = .1, .15
    while da > .02:
        n = min([(x[0], round(max(x[1] + s * da, 0), 4), round(max(x[2] + u * dl, 0), 4)) for s, u in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))], key=cost)
        if cost(n) < cost(x) - 1e-9: x = n
        else: da /= 2; dl /= 2
b = min(seen, key=seen.get); T = p.noise(256, 110, 2); c = p.run(V(b), T)[0]
sets, best = rr.tune(p, (fee, price)); n = old['best']; s = sets[n][best[n][1]]; c0 = p.run(s[1], T, real=s[2], per=s[3])[0]
res = dict(Z=Z, i=i, coarse=n, fine=list(b), tuned=seen[b], tuned_coarse=best[n][0], cost=c.mean(), coarse_cost=c0.mean(), change_pct=100 * (c.mean() / c0.mean() - 1),
           se_pct=100 * (c - c0).std(ddof=1) / len(c) ** .5 / c0.mean(), gap_bound=100 * (c.mean() / bd['bound'] - 1), settings=len(seen), sec=time.time() - t, paths=c.tolist())
json.dump(res, open(f'results/route_large/fine/z{Z}_{i}.json', 'w')); print({k: v for k, v in res.items() if k != 'paths'})
