"""Many-parcel experiments. Usage: python analysis/fleet_experiments.py results/fleet grid|random|sudden
grid.json:   simulated policies against the lower bound; random.json: revised H2 on random parameter sets;
sudden.json: surges nobody can foresee, against a bound that knows them in advance."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import json, sys, time
from itertools import product
from multiprocessing import Pool
import numpy as np
from fleet import *

SEEDS, FRESH, TUNE = range(1000, 1020), range(2000, 2100), range(2)                       # tuning and reporting never share a seed
TYPES = dict(hard=.3, pE=.3, pH=.05, qE=.8, qH=.4, uE=.6, uH=.5)  # assumed; chosen so that reattempts are used
WORLDS = dict(duration=duration_world, types=lambda: types_world(**TYPES))


def free_use(w):
    """Reattempts per parcel when capacity is free (least-cost LP)."""
    return bound(w, [1.], 1e6)[2].x.reshape(-1, 4)[:, R].sum()


def restart_family(w, lam=np.linspace(0, 8, 321)):
    Q = solve(w, lam, w.restart, False)
    return lam, Q, evaluate(w, np.eye(4)[Q.argmin(-1)])


def cell(job):
    name, surge, ratio, mu = job
    w = WORLDS[name](); clock = 'total' if w.keep else 'since'
    mu_t = demand(mu, surge)
    C = max(1, round(ratio * free_use(w) * mu)); c = C / mu
    b, lam_t, _ = bound(w, mu_t, C)
    lb, _, _ = bound(w, [float(mu)], C)
    flat = bound(w, [float(mu)], C)[1]
    Qt = solve_periodic(w, lam_t) if surge else solve(w, lam_t)
    pol = blind_policies(w.N)
    f, mix = frontier(*evaluate(w, pol), c)
    tabs = dict(price=price_table(Qt, lam_t, clock), index=index_table(w, Qt, clock),
                naive=naive_table(w, clock), blind=blind_table(w, pol, mix))
    if surge:
        tabs['static price'] = price_table(solve(w, flat), flat, clock)
    grid = [threshold_table(w, *x, clock) for x in product(range(0, 7), (2, 4, 6, 8, 10, 99), (0, 2, 4, 8))]
    tuned = [np.mean([simulate(w, g, C, mu_t, s, days=196)[0] for s in TUNE]) for g in grid]
    tabs['threshold'] = grid[int(np.argmin(tuned))]
    out = dict(world=name, surge=surge, ratio=ratio, mu=mu, C=C, bound=b / mu, steady_bound=lb / mu,
               price=[float(lam_t.min()), float(lam_t.max())], blind_limit=float(f))
    if w.keep:
        lam, Q, (co, us) = restart_family(w)
        i = np.flatnonzero(us <= c + 1e-12)[0] if (us <= c + 1e-12).any() else len(lam) - 1
        tabs['restart'] = price_table(Q[i:i + 1], lam[i:i + 1], 'since')
        out['restart_limit'] = float(frontier(co, us, c)[0]) if (us <= c + 1e-12).any() else None
    x = {k: np.array([simulate(w, t, C, mu_t, s) for s in SEEDS]) for k, t in tabs.items()}
    n = len(SEEDS); t975 = 2.093
    out['policies'] = {}
    y = 100 * (np.array([simulate(w, tabs['price'], C, mu_t, s)[0] for s in FRESH]) / out['bound'] - 1)
    out['price_fresh'] = [y.mean(), 1.984 * y.std(ddof=1) / len(y) ** .5]
    for k, v in x.items():
        gap, d = 100 * (v[:, 0] / out['bound'] - 1), 100 * (v[:, 0] - x['price'][:, 0]) / out['bound']
        out['policies'][k] = dict(cost=v[:, 0].mean(), gap=gap.mean(), gap_ci=t975 * gap.std(ddof=1) / n ** .5,
                                  over_price=d.mean(), over_price_ci=t975 * d.std(ddof=1) / n ** .5,
                                  use=v[:, 1].mean(), days=v[:, 2].mean())
    return out


RATIOS = (.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1., 1.25, 1.5, 2., 3., 5.)


def surge_path(path):
    g, hi, x = np.random.default_rng([path, 5]), False, []
    for _ in range(364):
        hi = g.random() < (.8 if hi else 1 / 23)
        x.append(3. if hi else 1.)
    return np.array(x)


def two_price(job):
    """Mean cost of a rule with one price on normal days and one on surge days. It sees only today's regime."""
    ratio, lam, paths, seeds = job
    w = duration_world(); p, q, u = w.plan
    go, nx = np.array([[22 / 23, 1 / 23], [.2, .8]]), np.minimum(np.arange(w.A + 1) + 1, w.A)
    Q = np.full((2, w.N + 1, w.A + 1, 4), np.inf)
    Q[..., D], Q[..., B_] = w.cD + (1 - u) * w.B, w.B
    V = np.zeros(Q.shape[:3])
    while True:
        E = np.tensordot(go, V, 1)
        for i in range(2):
            Q[i, :, :, W] = (1 - p) * (w.h + E[i][:, nx])
            Q[i, :-1, :, R] = w.cR + lam[i] + (1 - q[:-1]) * (w.h + E[i][1:, :1])
        old, V = V, Q.min(-1)
        if np.abs(V - old).max() < 1e-10:
            break
    C, out = round(ratio * free_use(w) * 100), []
    for k in paths:
        x = surge_path(k); i = (x > 1).astype(int)
        tab = price_table(Q[i], np.array(lam)[i], 'since')
        out.append(np.mean([simulate(w, tab, C, 100 * x / x.mean(), s, 364, 364)[0] for s in seeds]))
    return out


def sudden(job):
    """Surge starts and ends at random (mean 23 normal days, 5 surge days at three times the rate)."""
    name, ratio, path = job
    w = WORLDS[name](); clock = 'total' if w.keep else 'since'
    x = surge_path(path)
    mu_t = 100 * x / x.mean()
    C = round(ratio * free_use(w) * 100)
    lp, lam_t, _ = bound(w, mu_t, C)
    Qt = solve_periodic(w, lam_t)
    b = (mu_t @ Qt[:, 0, 0].min(-1) - C * lam_t.sum()) / len(mu_t)   # dual value: a valid bound for any prices >= 0
    flat = bound(w, [100.], C)[1]
    tabs = dict(foresight=price_table(Qt, lam_t, clock), static=price_table(solve(w, flat), flat, clock),
                naive=naive_table(w, clock))
    return dict(world=name, ratio=ratio, path=path, surge_days=int((x > 1).sum()), bound=b / 100, lp_minus_dual=(lp - b) / 100,
                gap={k: 100 * (np.mean([simulate(w, t, C, mu_t, s, 364, 364)[0] for s in range(3000, 3010)]) / (b / 100) - 1)
                     for k, t in tabs.items()})


def random_set(job):
    kind, seed = job
    g = np.random.default_rng([seed, 99, kind == 'types'])
    U = g.uniform
    cost = dict(h=U(.2, 1), cR=1., cD=U(1, 4), B=U(3, 12))
    if kind == 'duration':
        w = duration_world(U(.05, .5), U(.01, .1), U(.4, .9), U(.2, .6), U(.05, .4), U(.5, .95),
                           U(.2, .5), U(.2, .5), U(.6, .95), U(.6, 1), **cost)
    else:
        pH, qH, uH = U(.01, .1), U(.05, .5), U(.2, .7)
        w = types_world(U(.1, .6), U(pH + .1, .7), pH, U(qH + .1, .95), qH, U(uH, .95), uH, **cost)
    use = free_use(w)
    if use < .05:
        return dict(kind=kind, use=float(use))
    co, us = evaluate(w, blind_policies(w.N))
    re = restart_family(w)[2] if w.keep else None
    b, f, r = [], [], []
    for x in RATIOS:
        b.append(bound(w, [1.], x * use)[0] if x < 1 else bound(w, [1.], use)[0] if x == 1 else b[-1]); f.append(float(frontier(co, us, x * use)[0]))
        if w.keep:
            r.append(float(frontier(*re, x * use)[0]) if re[1].min() <= x * use else None)
    return dict(kind=kind, use=float(use), bound=b, blind=f, restart=r)


def summary(rows):
    out = {}
    for kind in ('duration', 'types'):
        k = [r for r in rows if r['kind'] == kind]; a = [r for r in k if 'bound' in r]
        b, f = (np.array([r[x] for r in a]) for x in ('bound', 'blind'))
        assert (f >= b - 1e-6).all(), 'a blind policy beat the bound'
        o = dict(sets=len(k), reattempts_used=len(a))
        for lab, L in (('relative', 100 * (f / b - 1)), ('absolute', f - b)):
            big = L.max(1) > (1 if lab == 'relative' else .02)
            i, d = L[big].argmax(1), np.diff(L[big], axis=1); eps = 1e-6
            o[lab] = dict(material=int(big.sum()), peak_tightest=int((i == 0).sum()), peak_loosest=int((i == len(RATIOS) - 1).sum()),
                          peak_between=int(((i > 0) & (i < len(RATIOS) - 1)).sum()),
                          rises_with_scarcity=int((d <= eps).all(1).sum()), falls_with_scarcity=int((d >= -eps).all(1).sum()),
                          median={str(x): round(float(np.median(L[:, j])), 3) for j, x in enumerate(RATIOS)},
                          p90={str(x): round(float(np.quantile(L[:, j], .9)), 3) for j, x in enumerate(RATIOS)})
        out[kind] = o
    return out


if __name__ == '__main__':
    out, part, t0 = sys.argv[1], sys.argv[2], time.time()
    fn, jobs, procs = dict(
        grid=(cell, [(n, s, r, 100) for n in WORLDS for s in (False, True) for r in (.25, .5, .75, 1., 1.5)] +
              [(n, False, .5, m) for n in WORLDS for m in (500, 20, 5)], 5),
        random=(random_set, [(k, s) for k in ('duration', 'types') for s in range(300)], 3),
        sudden=(sudden, [(n, r, k) for n in WORLDS for r in (.75, 1., 1.25) for k in range(8)], 6))[part]
    if part == 'grid':
        jobs.sort(key=lambda j: -j[3])
    with Pool(procs) as p:
        res = p.map(fn, jobs, chunksize=1)
    if part == 'random':
        res = dict(ratios=RATIOS, summary=summary(res), sets=res)
        print(json.dumps(res['summary']))
    json.dump(res, open(f'{out}/{part}.json', 'w'), indent=1, default=float)
    if part == 'sudden':
        print('largest |LP - dual| per parcel', max(abs(r['lp_minus_dual']) for r in res))
        L = [(a, b) for a in np.arange(0, .81, .1) for b in np.arange(0, 1.01, .2)]
        for q in (.75, 1., 1.25):                               # tuned on paths 100-103, reported on paths 0-7
            with Pool(procs) as p:
                lam = L[int(np.argmin([np.mean(y) for y in p.map(two_price, [(q, y, range(100, 104), (0,)) for y in L])]))]
                y = p.map(two_price, [(q, lam, [k], range(3000, 3010)) for k in range(8)])
            for i in res:
                if (i['world'], i['ratio']) == ('duration', q):
                    i['gap']['two prices'] = 100 * (y[i['path']][0] / i['bound'] - 1); i['two_prices'] = lam
            print(q, 'two prices', lam)
        json.dump(res, open(f'{out}/{part}.json', 'w'), indent=1, default=float)
        for n, q in product(WORLDS, (.75, 1., 1.25)):
            k = [r['gap'] for r in res if (r['world'], r['ratio']) == (n, q)]
            print('sudden', n, q, {m: f"{np.mean([i[m] for i in k]):.2f} (max {max(i[m] for i in k):.2f})" for m in k[0]})
    if part == 'grid':
        for r in sorted(res, key=lambda r: (r['world'], r['surge'], r['mu'], r['ratio'])):
            print(r['world'], 'surge' if r['surge'] else 'steady', 'mu', r['mu'], 'ratio', r['ratio'], 'C', r['C'], 'bound', round(r['bound'], 3),
                  'price', np.round(r['price'], 2), 'fresh', np.round(r['price_fresh'], 2))
            print('   ', {k: f"{v['gap']:.2f}±{v['gap_ci']:.2f}" for k, v in r['policies'].items()})
    print(round(time.time() - t0), 's')
