"""Exact gaps of simple rules on random three-zone problems.
Usage: python -X utf8 analysis/route_random.py results/route PART PARTS [N]   (each part writes its own file)"""
import json, sys, time
import numpy as np
from route_exact import make, rules

def draw(seed):
    g = np.random.default_rng([7, seed])
    ang, rad = g.uniform(0, 2 * np.pi, 3), g.uniform(.4, 1.6, 3)
    U = g.uniform
    pf, qf, uf = U(0, .15), U(.05, .5), U(.1, .5)
    return dict(xy=[(float(r * np.cos(t)), float(r * np.sin(t))) for r, t in zip(rad, ang)],
                scale=float(np.exp(U(np.log(.1), np.log(1.5)))), rho=[float(x) for x in U(.3, 1., 3)], C=int(g.integers(1, 6)),
                h=float(U(.1, 1.2)), cR=1., cD=float(U(1, 4)), B=float(U(4, 15)),
                ch=[float(x) for x in (U(0, .4), pf, U(.2, .95), U(.1, .9 - qf), qf, U(.2, .95), U(0, .9 - uf), uf, U(.2, .95), U(.6, 1))])

if __name__ == '__main__':
    path, part, parts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    res, t0 = [], time.time()
    for i in range(part, int(sys.argv[4]) if len(sys.argv) > 4 else 60, parts):
        k = draw(i)
        res.append(dict(seed=i, **{a: k[a] for a in ('scale', 'C', 'h', 'cD', 'B')}, **rules(make(**k))))
        json.dump(res, open(f'{path}/random_{part}.json', 'w'), indent=1)
    print(part, len(res), round(time.time() - t0))
