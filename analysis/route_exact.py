"""Small delivery problem with routing cost, solved exactly.

Z zones; at most one new parcel a day per zone (chance rho). A parcel is (n failed attempts, a days since the last
event) and has a storage deadline of L days. Each day every parcel waits, is reattempted, or exits (the cheaper of
redirect and return). Cost of a day's reattempts: cR per stop + shortest tour depot -> chosen zones -> depot.
At most C reattempts a day. Everything is computed exactly: no sampling.
"""
from itertools import permutations, product
import numpy as np
from numba import njit
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


class Zone:
    """Zone-level states and state-action pairs. slots[g] = possible (n, a) of a parcel of total age g."""
    def __init__(s, p, q, u, rho, h, cR, cD, B, N, L, C=99):
        exit_ = np.minimum(cD + (1 - u) * B, B)
        slots = [[(0, 0)]]
        for g in range(1, L):
            slots.append(sorted({(n, a + 1) for n, a in slots[-1]} | {(n + 1, 0) for n, a in slots[-1] if n < N}))
        s.slots, s.L = slots, L
        s.states = list(product(*[range(len(x) + 1) for x in slots]))      # 0 = no parcel of that age
        idx = {x: i for i, x in enumerate(s.states)}
        P, cost, k, start, acts = [], [], [], [0], []
        for st in s.states:
            opts = [[None] if c == 0 else [0, 2] + ([1] if slots[g][c - 1][0] < N else []) for g, c in enumerate(st)]
            for act in product(*opts):
                if act.count(1) > C:
                    continue
                dist, c0, kr = {(0,): 1 - rho, (1,): rho}, 0., 0
                for g, (c, x) in enumerate(zip(st, act)):
                    out = {0: 1.}
                    if c:
                        n, a = slots[g][c - 1]
                        if x == 2:
                            c0 += exit_[n, a]
                        else:
                            ok = (q if x else p)[n, a]
                            c0 += (cR if x else 0) + (1 - ok) * (h + (B if g == L - 1 else 0))
                            kr += x
                            if g < L - 1:
                                out = {0: ok, slots[g + 1].index((n + 1, 0) if x else (n, a + 1)) + 1: 1 - ok}
                    if g < L - 1:
                        dist = {d + (o,): v * w for d, v in dist.items() for o, w in out.items()}
                row = np.zeros(len(idx))
                for d, v in dist.items():
                    row[idx[d]] += v
                P.append(row); cost.append(c0); k.append(kr); acts.append(act)
            start.append(len(P))
        s.P, s.cost, s.k, s.start, s.acts = np.array(P), np.array(cost), np.array(k), np.array(start), acts


def tours(xy):
    """Shortest tour length from the depot (origin) for each set of zones (bit mask)."""
    Z = len(xy)
    t = np.zeros(1 << Z)
    for m in range(1, 1 << Z):
        z = [i for i in range(Z) if m >> i & 1]
        t[m] = min(sum(np.linalg.norm(np.subtract(a, b)) for a, b in zip([(0, 0)] + [xy[i] for i in o], [xy[i] for i in o] + [(0, 0)]))
                   for o in permutations(z))
    return t


@njit(cache=True)
def _best(EV, c1, c2, c3, k1, k2, k3, s1, s2, s3, tour, C, a0, i1, V, pol):
    """min over joint actions for one state i1 of zone 1. EV: (n1, m2, m3)."""
    for i2 in range(len(s2) - 1):
        for i3 in range(len(s3) - 1):
            best, arg = np.inf, (0, 0, 0)
            for x in range(EV.shape[0]):
                ka = k1[a0 + x]
                if ka > C: continue
                for y in range(s2[i2], s2[i2 + 1]):
                    kb = ka + k2[y]
                    if kb > C: continue
                    m = (ka > 0) + 2 * (k2[y] > 0)
                    cc = c1[a0 + x] + c2[y]
                    for z in range(s3[i3], s3[i3 + 1]):
                        if kb + k3[z] > C: continue
                        v = cc + c3[z] + tour[m + 4 * (k3[z] > 0)] + EV[x, y, z]
                        if v < best - 1e-12:
                            best, arg = v, (a0 + x, y, z)
            V[i1, i2, i3] = best
            pol[i1, i2, i3, 0], pol[i1, i2, i3, 1], pol[i1, i2, i3, 2] = arg


@njit(cache=True)
def _pick(EV, pol, a0, i1, out):
    for i2 in range(pol.shape[1]):
        for i3 in range(pol.shape[2]):
            out[i1, i2, i3] = EV[pol[i1, i2, i3, 0] - a0, pol[i1, i2, i3, 1], pol[i1, i2, i3, 2]]


class Problem:
    def __init__(s, zones, tour, C):
        s.z, s.tour, s.C = zones, tour, C
        s.shape = tuple(len(z.states) for z in zones)

    def _ev(s, V):
        A = np.einsum('ajk,yj->ayk', V, s.z[1].P, optimize=True)            # zone 2 contracted
        for i in range(s.shape[0]):
            a0, a1 = s.z[0].start[i:i + 2]
            X = np.tensordot(s.z[0].P[a0:a1], A, 1)
            yield i, a0, X @ s.z[2].P.T

    def greedy(s, V, tour=None, per=0.):
        """Best joint action when the future is valued by V; tour/per replace the true routing cost if given."""
        out, pol = np.empty(s.shape), np.empty(s.shape + (3,), np.int64)
        t = np.asarray(s.tour if tour is None else tour, float)
        a, b, c = s.z
        for i, a0, EV in s._ev(V):
            _best(EV, a.cost + per * a.k, b.cost + per * b.k, c.cost + per * c.k, a.k, b.k, c.k, a.start, b.start, c.start, t, s.C, a0, i, out, pol)
        return out, pol

    def value(s, pol, tol=1e-7, V=None):
        """Exact long-run cost per day of a policy and its relative values."""
        a, b, c = s.z
        x, y, z = pol[..., 0], pol[..., 1], pol[..., 2]
        r = a.cost[x] + b.cost[y] + c.cost[z] + s.tour[(a.k[x] > 0) + 2 * (b.k[y] > 0) + 4 * (c.k[z] > 0)]
        V, new = np.zeros(s.shape) if V is None else V, np.empty(s.shape)
        while True:
            for i, a0, EV in s._ev(V):
                _pick(EV, pol, a0, i, new)
            d = r + new - V
            V = V + d - d[0, 0, 0]
            if np.ptp(d) < tol:
                return (d.max() + d.min()) / 2, V

    def optimal(s, tol=1e-7):
        V = np.zeros(s.shape)
        while True:
            new, pol = s.greedy(V)
            d = new - V
            if np.ptp(d) < tol:
                return (d.max() + d.min()) / 2, V, pol
            V = new - new[0, 0, 0]

    def bound(s):
        """LP over each zone's expected flows and the chance y(S) of visiting each set S.
        Lower bound for every policy. Also returns zone values (duals) and prices."""
        n, S = [len(z.cost) for z in s.z], s.shape
        o, e = np.r_[0, np.cumsum(n)], np.r_[0, np.cumsum(S)]
        nv = o[-1] + 8
        rows, cols, vals = [], [], []
        def add(i, j, v): rows.append(np.broadcast_to(i, np.shape(j))); cols.append(j); vals.append(np.broadcast_to(v, np.shape(j)).astype(float))
        for z, Zn in enumerate(s.z):
            sa = np.arange(n[z]); st = np.repeat(np.arange(S[z]), np.diff(Zn.start))
            rows.append(e[z] + st); cols.append(o[z] + sa); vals.append(np.ones(n[z]))
            i, j = np.nonzero(Zn.P); rows.append(e[z] + j); cols.append(o[z] + i); vals.append(-Zn.P[i, j])
            add(e[-1] + z, o[z] + sa, 1.)
        add(e[-1] + 3, o[-1] + np.arange(8), 1.)
        Aeq = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (e[-1] + 4, nv)).tocsr()
        beq = np.r_[np.zeros(e[-1]), np.ones(4)]
        Aub, bub = np.zeros((4, nv)), np.array([0, 0, 0, float(s.C)])
        for z, Zn in enumerate(s.z):
            Aub[z, o[z]:o[z + 1]] = Zn.k > 0
            Aub[z, o[-1]:] = -np.array([m >> z & 1 for m in range(8)])
            Aub[3, o[z]:o[z + 1]] = Zn.k
        r = linprog(np.r_[np.concatenate([z.cost for z in s.z]), s.tour], A_eq=Aeq, b_eq=beq, A_ub=Aub, b_ub=bub, method='highs')
        assert r.status == 0, r.message
        y = r.eqlin.marginals
        return r.fun, [y[e[z]:e[z + 1]] for z in range(3)], -r.ineqlin.marginals

    def bias(s, fee, lam):
        """Relative values of each zone on its own when a visit costs fee[z] and a stop lam extra."""
        out = []
        for Zn, f in zip(s.z, fee):
            r, v = Zn.cost + f * (Zn.k > 0) + lam * Zn.k + 1e6 * (Zn.k > s.C), np.zeros(len(Zn.states))
            while True:
                new = np.minimum.reduceat(r + Zn.P @ v, Zn.start[:-1])
                d = new - v
                v = new - new[0]
                if np.ptp(d) < 1e-10: break
            out.append(v)
        return out


def add3(v):
    return v[0][:, None, None] + v[1][None, :, None] + v[2][None, None, :]


def rules(pr, grid=(0, .3, .6, 1, 1.5, 2.5, 4)):
    """Exact gap (%) of each rule above the optimum; tuned rules take their best setting."""
    opt, V0, pol = pr.optimal(1e-6)
    lb, _, dual = pr.bound()
    zero, out, best = np.zeros(8), {}, {}
    def run(name, val, **kw):
        g, V = pr.value(pr.greedy(val, **kw)[1], 1e-5, V0)          # started at the optimal values
        if name not in best or g < best[name][0]: best[name] = (g, V)
    for f in grid:
        v = add3(pr.bias((0, 0, 0), f))                         # each parcel priced alone (no batching in its value)
        run('price, blind to routes', v, tour=zero, per=f)
        run('price, true tour today', v)
    run('zone prices from the bound', add3(pr.bias(dual[:3], dual[3])))
    base = pr.tour[[1, 2, 4]]
    for th in (.25, .5, .75):
        for l in (0, .5, 1.5):
            run('zone prices, tuned', add3(pr.bias(th * base, l)))
    run('myopic', np.zeros(pr.shape))
    for name in ('price, true tour today', 'zone prices from the bound'):
        g, V = pr.value(pr.greedy(best[name][1])[1], 1e-5, V0)
        best[name + ' + one improvement'] = (g, V)
    out = {k: round(100 * (g / opt - 1), 4) for k, (g, _) in best.items()}
    used = float(np.mean(sum(z.k[pol[..., i]] for i, z in enumerate(pr.z)) > 0))
    return dict(optimum=opt, states_with_reattempts=used, bound_below=round(100 * (1 - lb / opt), 3), gap=out)


def chances(p0, pf, dp, q0, qf, dq, u0, uf, du, s, N, L):
    a, m = np.arange(L + 1), (s ** np.arange(N + 1))[:, None]
    return [m * (f + d * r ** a) for f, d, r in [(pf, p0, dp), (qf, q0, dq), (uf, u0, du)]]


def make(xy, scale, rho, C, N=2, L=3, h=.6, cR=1., cD=1.8, B=6., ch=(.30, .05, .6, .45, .30, .75, .45, .45, .8, .8)):
    p, q, u = chances(*ch, N, L)
    return Problem([Zone(p, q, u, r, h, cR, cD, B, N, L, C) for r in rho], scale * tours(xy), C)


TRIANGLE = [(np.cos(t), np.sin(t)) for t in (0, 2 * np.pi / 3, 4 * np.pi / 3)]
