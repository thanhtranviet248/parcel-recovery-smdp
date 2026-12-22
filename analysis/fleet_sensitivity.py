"""Large-fleet calculations without sampling noise. Usage: python analysis/fleet_sensitivity.py results/fleet
sensitivity.json: (A) loss of age-blind rules as the fall of the waiting chance weakens,
                  (B) loss of price rules planned with wrong curves,
                  (C) loss of rules that see only whether the parcel has waited at least k days."""
import json, sys
from itertools import product
import numpy as np
from fleet import *
from fleet_experiments import TYPES

RATIOS = (.05, .1, .2, .25, .3, .4, .5, .6, .7, .75, .8, .9, 1., 1.25, 1.5, 2., 3., 5.)
SHOW = (.25, .5, .75, 1., 1.5)
RHO = (1., .9, .8, .75, .7, .6, .5, .4, .3, .2, 1 / 7)
LAM = np.linspace(0, 8, 321)


def world(rho=1 / 7, variant='p only'):
    """Default first world with p_0(0) = 0.35 and p_0(a) -> 0.35 * rho.
    'p only': q and u fall as in the default; 'q, u constant': they stay at their day-0 values;
    'all': q and u keep the same fraction rho as p."""
    kw = {'p only': {}, 'q, u constant': dict(q0=0., qf=.75, u0=0., uf=.9),
          'all': dict(q0=.75 * (1 - rho), qf=.75 * rho, u0=.9 * (1 - rho), uf=.9 * rho)}[variant]
    return duration_world(p0=.35 * (1 - rho), pf=.35 * rho, **kw)


def bounds(w, ratios):
    use = bound(w, [1.], 1e6)[2].x.reshape(-1, 4)[:, R].sum()
    return use, np.array([bound(w, [1.], min(x, 1.) * use)[0] for x in ratios])


def loss(w, pol, ratios):
    """Loss (%) over the bound of the best mix of the given policies, per capacity ratio."""
    use, b = bounds(w, ratios)
    co, us = evaluate(w, pol)
    return use, [100 * (frontier(co, us, x * use)[0] / y - 1) for x, y in zip(ratios, b)]


def planned(w, plan):
    """Price rules that are optimal for the believed chances `plan`, as policies."""
    return np.eye(4)[solve(w, LAM, plan, False).argmin(-1)]


def bucket_policies(N, A, k, grid=(.25, .5, 1.)):
    """Policies that see n and whether a >= k: each day act with a fixed chance, else wait."""
    e = np.eye(4)
    opt = [e[W]] + [x * e[j] + (1 - x) * e[W] for j in (R, D, B_) for x in grid]
    last = [o for o in opt if o[R] == 0]
    opt, last = np.array(opt), np.array(last)
    young = np.arange(A + 1) < k
    sets = [opt, opt] * N + [last, last]
    for idx in np.array_split(np.array(list(product(*[range(len(s)) for s in sets]))), 40):
        pol = np.empty((len(idx), N + 1, A + 1, 4))
        for n in range(N + 1):
            pol[:, n, young], pol[:, n, ~young] = sets[2 * n][idx[:, 2 * n], None], sets[2 * n + 1][idx[:, 2 * n + 1], None]
        yield pol


def bucket_loss(w, k, ratios):
    use, b = bounds(w, ratios)
    r = [evaluate(w, blind_policies(w.N))] + [evaluate(w, p) for p in bucket_policies(w.N, w.A, k)]
    co, us = np.concatenate([x[0] for x in r]), np.concatenate([x[1] for x in r])
    return [100 * (frontier(co, us, x * use)[0] / y - 1) for x, y in zip(ratios, b)]


if __name__ == '__main__':
    out = dict(ratios=RATIOS, show=SHOW, strength=[], wrong=[], buckets=[])
    for flat, rho in product(('p only', 'q, u constant', 'all'), RHO):
        w = world(rho, flat)
        use, L = loss(w, blind_policies(w.N), RATIOS)
        out['strength'].append(dict(rho=rho, variant=flat, use=use, blind=L))
        print('strength', flat, round(rho, 3), 'use', round(use, 2), 'max', round(max(L), 2),
              [round(L[RATIOS.index(x)], 1) for x in SHOW], flush=True)
    w = world()
    p, q, u = w.plan
    a, m = np.arange(w.A + 1), (.8 ** np.arange(w.N + 1))[:, None]
    beliefs = {f'rho {r:.2f}': (world(r).plan[0], q, u) for r in (0., .05, 1 / 7, .3, .5, .75, 1.)}
    beliefs.update({f'rate {r:.1f}': (m * (.05 + .30 * r ** a), q, u) for r in (.3, .45, .75, .9)})
    beliefs.update({f'all x{k:.1f}': tuple(np.clip(k * x, 0, 1) for x in w.plan) for k in (.7, .85, 1.15, 1.3)})
    beliefs['no fall in p, q, u'] = tuple(np.repeat(x.mean(1, keepdims=True), w.A + 1, 1) for x in w.plan)
    blind = loss(w, blind_policies(w.N), SHOW)[1]
    for name, plan in beliefs.items():
        L = loss(w, planned(w, plan), SHOW)[1]
        out['wrong'].append(dict(belief=name, loss=L, blind=blind))
        print('wrong', name, np.round(L, 2), flush=True)
    print('blind', np.round(blind, 2))
    for rho, k in product((1 / 7, .75), (1, 2, 3, 4)):
        L = bucket_loss(world(rho), k, SHOW)
        out['buckets'].append(dict(rho=rho, k=k, loss=L))
        print('bucket', round(rho, 3), k, np.round(L, 2), flush=True)
    w = types_world(**TYPES)
    for k in (1, 2, 3, 5, 8):
        L = bucket_loss(w, k, SHOW)
        out['buckets'].append(dict(world='types', k=k, loss=L))
        print('bucket types', k, np.round(L, 2), flush=True)
    out['blind_types'] = loss(w, blind_policies(w.N), SHOW)[1]
    print('blind types', np.round(out['blind_types'], 2))
    json.dump(out, open(f'{sys.argv[1]}/sensitivity.json', 'w'), indent=1, default=float)
