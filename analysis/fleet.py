"""Many parcels sharing a daily reattempt limit: worlds, planning models, lower bound, simulator.

World "duration": waiting itself lowers the chances; the clock restarts after a failed attempt.
World "types":    each parcel is easy or hard with constant chances. The number of failed attempts n
                  and the total days waited w determine the belief, so (n, w) is the full history.
Timing: arrivals join at the start of the day, every parcel gets one action, outcomes follow.
"""
from itertools import product
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

W, R, D, B_ = range(4)


class World:
    """types: list of (share, p, q, u) with arrays (N+1, A+1), clock = days since the last event.
    plan: chances of the full-history planning model; keep=True if its clock does not restart."""
    def __init__(s, types, plan, keep, h, cR, cD, B):
        s.types, s.plan, s.keep, s.h, s.cR, s.cD, s.B = types, plan, keep, h, cR, cD, B
        s.N, s.A = plan[0].shape[0] - 1, plan[0].shape[1] - 1


def duration_world(p0=.30, pf=.05, dp=.6, q0=.45, qf=.30, dq=.75, u0=.45, uf=.45, du=.8, s=.8,
                   h=.6, cR=1., cD=1.8, B=6., N=2, A=14):
    a, m = np.arange(A + 1), (s ** np.arange(N + 1))[:, None]
    x = tuple(m * (f + d * r ** a) for f, d, r in [(pf, p0, dp), (qf, q0, dq), (uf, u0, du)])
    return World([(1., *x)], x, False, h, cR, cD, B)


def types_world(hard=.3, pE=.6, pH=.05, qE=.8, qH=.15, uE=.95, uH=.5, h=.6, cR=1., cD=1.8, B=6., N=2, A=25):
    n, w = np.arange(N + 1)[:, None], np.arange(A + 1)[None]
    odds = hard / (1 - hard) * ((1 - pH) / (1 - pE)) ** w * ((1 - qH) / (1 - qE)) ** n
    z = odds / (1 + odds)
    plan = tuple((1 - z) * e + z * y for e, y in [(pE, pH), (qE, qH), (uE, uH)])
    one = np.ones((N + 1, A + 1))
    W_ = World([(1 - hard, pE * one, qE * one, uE * one), (hard, pH * one, qH * one, uH * one)], plan, True, h, cR, cD, B)
    W_.restart = tuple(np.tile(x[0], (N + 1, 1)) for x in plan)   # clock and belief restart after a failure
    return W_


def solve(w, lam, plan=None, keep=None):
    """Exact single-parcel solution for a vector of constant prices: Q (L, N+1, A+1, 4)."""
    p, q, u = plan or w.plan
    keep = w.keep if keep is None else keep
    lam = np.atleast_1d(np.asarray(lam, float))
    Q = np.full((len(lam), w.N + 1, w.A + 1, 4), np.inf)
    Vn = None
    for n in range(w.N, -1, -1):
        if n < w.N:
            Q[:, n, :, R] = w.cR + lam[:, None] + (1 - q[n]) * (w.h + (Vn if keep else Vn[:, :1]))
        Q[:, n, :, D] = w.cD + (1 - u[n]) * w.B
        Q[:, n, :, B_] = w.B
        V = np.empty((len(lam), w.A + 1))
        best = Q[:, n, w.A, 1:].min(1)
        t = p[n, w.A]
        Q[:, n, w.A, W] = np.where((1 - t) * w.h <= t * best, (1 - t) * w.h / max(t, 1e-300), (1 - t) * (w.h + best))
        V[:, w.A] = Q[:, n, w.A].min(1)
        for a in range(w.A - 1, -1, -1):
            Q[:, n, a, W] = (1 - p[n, a]) * (w.h + V[:, a + 1])
            V[:, a] = Q[:, n, a].min(1)
        Vn = V
    return Q


def solve_periodic(w, lam_t, tol=1e-10):
    """Same model with a price for each day of the cycle: Q (P, N+1, A+1, 4)."""
    p, q, u = w.plan
    P, nx = len(lam_t), np.minimum(np.arange(w.A + 1) + 1, w.A)
    Q = np.full((P, w.N + 1, w.A + 1, 4), np.inf)
    Q[..., D], Q[..., B_] = w.cD + (1 - u) * w.B, w.B
    V = np.zeros((w.N + 1, w.A + 1))
    while True:
        old = V
        for t in range(P - 1, -1, -1):
            Q[t, :, :, W] = (1 - p) * (w.h + V[:, nx])
            nxt = V[1:] if w.keep else V[1:, :1]
            Q[t, :-1, :, R] = w.cR + lam_t[t] + (1 - q[:-1]) * (w.h + nxt)
            V = Q[t].min(-1)
        if np.abs(V - old).max() < tol:
            return Q


def bound(w, mu_t, C):
    """Lower bound on long-run cost per day over a cycle (LP over expected flows) and daily prices.
    Valid for every policy that uses at most C reattempts a day, whatever the arrival distribution."""
    p, q, u = w.plan
    P, S1, S2 = len(mu_t), w.N + 1, w.A + 1
    unit = np.mean(mu_t)                                        # solve per parcel: better scaled
    mu_t, C = np.asarray(mu_t) / unit, C / unit
    ix = lambda t, n, a: ((t % P) * S1 + n) * S2 + a
    r, c, v, cost = [], [], [], np.zeros(P * S1 * S2 * 4)
    cap = []
    for t, n, a in product(range(P), range(S1), range(S2)):
        i = ix(t, n, a)
        for k in range(4):
            r.append(i); c.append(4 * i + k); v.append(1.)
        r.append(ix(t + 1, n, min(a + 1, w.A))); c.append(4 * i + W); v.append(-(1 - p[n, a]))
        cost[4 * i:4 * i + 4] = (1 - p[n, a]) * w.h, w.cR + (1 - q[n, a]) * w.h, w.cD + (1 - u[n, a]) * w.B, w.B
        if n < w.N:
            r.append(ix(t + 1, n + 1, a if w.keep else 0)); c.append(4 * i + R); v.append(-(1 - q[n, a]))
        cap.append((t, 4 * i + R))
    m = P * S1 * S2
    b = np.zeros(m)
    b[[ix(t, 0, 0) for t in range(P)]] = mu_t
    ub = [(0, None)] * (4 * m)
    for t, n, a in product(range(P), [w.N], range(S2)):
        ub[4 * ix(t, n, a) + R] = (0, 0)
    ct, cx = zip(*cap)
    for method, pre in (('highs', True), ('highs-ds', False), ('highs-ipm', True), ('highs-ipm', False)):
        s = linprog(cost, A_eq=coo_matrix((v, (r, c)), (m, 4 * m)).tocsr(), b_eq=b,
                    A_ub=coo_matrix((np.ones(len(ct)), (ct, cx)), (P, 4 * m)).tocsr(), b_ub=np.full(P, float(C)),
                    bounds=ub, method=method, options=dict(presolve=pre))
        if s.status != 4:                                       # 4 = numerical trouble: try another algorithm
            break
    assert s.status == 0, s.message
    return unit * s.fun / P, np.maximum(-s.ineqlin.marginals, 0), s


def evaluate(w, pol):
    """True expected cost and reattempts per parcel of policies pol (K, N+1, A+1 or 1, 4), probabilities;
    the policy sees n and days since the last event only."""
    pol = np.broadcast_to(pol, pol.shape[:2] + (w.A + 1, 4))
    tot = np.zeros((2, len(pol)))
    for share, p, q, u in w.types:
        nxt = np.zeros((2, len(pol)))
        for n in range(w.N, -1, -1):
            for a in range(w.A, -1, -1):
                x = pol[:, n, a]
                f = 1 - q[n, a]
                now = np.stack([x[:, W] * (1 - p[n, a]) * w.h + x[:, R] * (w.cR + f * w.h) +
                                x[:, D] * (w.cD + (1 - u[n, a]) * w.B) + x[:, B_] * w.B, x[:, R]]) + x[:, R] * f * nxt
                stay = x[:, W] * (1 - p[n, a])
                v = now / (1 - stay) if a == w.A else now + stay * v
            nxt = v
        tot += share * nxt
    return tot


def frontier(cost, use, c):
    """Cheapest per-parcel mix of the given policies with mean use <= c: cost, [(index, weight), ...]."""
    ok = np.flatnonzero(use <= c + 1e-12)
    i = ok[cost[ok].argmin()]
    best, mix = cost[i], [(int(i), 1.)]
    o = np.lexsort((cost, use))
    hull = []
    for k in o:
        while hull and cost[k] <= cost[hull[-1]] and use[k] <= use[hull[-1]] + 1e-12:
            hull.pop()
        while len(hull) > 1 and ((cost[hull[-1]] - cost[hull[-2]]) * (use[k] - use[hull[-2]]) >=
                                 (cost[k] - cost[hull[-2]]) * (use[hull[-1]] - use[hull[-2]])):
            hull.pop()
        hull.append(k)
    for i, j in zip(hull, hull[1:]):
        if use[i] <= c < use[j]:
            y = (c - use[i]) / (use[j] - use[i])
            if (1 - y) * cost[i] + y * cost[j] < best - 1e-12:
                best, mix = (1 - y) * cost[i] + y * cost[j], [(int(i), 1 - y), (int(j), y)]
    return best, mix


def blind_policies(N, grid=(.1, .25, .5, .75, 1.)):
    """All policies that ignore waiting time: each day act (R, D or B) with a fixed chance, else wait."""
    opt = [np.eye(4)[W]] + [x * np.eye(4)[k] + (1 - x) * np.eye(4)[W] for k in (R, D, B_) for x in grid]
    last = [o for o in opt if o[R] == 0]
    return np.array([list(c) for c in product(*([opt] * N + [last]))])[:, :, None, :]


# ---- policies as tables: score[t, g, n, a] ranks reattempts (-inf = never), alt = action if not served
def table(score, alt, clock, act=1., weights=(1.,), random_ties=False):
    return dict(score=score, alt=alt, clock=clock, act=act, weights=np.array(weights), random_ties=random_ties)


def price_table(Q, lam_t, clock):
    """Rank by saving at the current price; idle capacity goes to any parcel with a saving before the price."""
    rest = np.where(np.arange(4) == R, np.inf, Q)
    lam = np.asarray(lam_t)[:, None, None]
    save = rest.min(-1) - (Q[..., R] - lam)
    return table(np.where(save > 1e-9, save, -np.inf)[:, None], rest.argmin(-1)[:, None], clock)


def index_table(w, Qt, clock, top=12., m=2401):
    """Whittle index: highest price at which reattempting is still optimal. Qt gives the unserved action."""
    g = np.linspace(0, top, m)
    Q = solve(w, g)
    want = Q[..., R] <= np.delete(Q, R, -1).min(-1) + 1e-12
    idx = np.where(want.any(0), g[m - 1 - want[::-1].argmax(0)], -np.inf)
    rest = np.where(np.arange(4) == R, np.inf, Qt)
    return table(np.where(idx > 0, idx, -np.inf)[None, None], rest.argmin(-1)[:, None], clock)


def naive_table(w, clock):
    """Best rule for a parcel alone (free capacity); oldest first, the unserved wait."""
    act = solve(w, 0)[0].argmin(-1)
    age = np.broadcast_to(np.arange(w.A + 1.), act.shape)
    return table(np.where(act == R, age, -np.inf)[None, None], np.where(act == R, W, act)[None, None], clock)


def threshold_table(w, tau, delta, last, clock):
    """Reattempt from day tau, oldest first; redirect from day delta (day `last` after the last attempt)."""
    a = np.arange(w.A + 1.)
    score = np.tile(np.where(a >= tau, a, -np.inf), (w.N + 1, 1)); score[-1] = -np.inf
    alt = np.tile(np.where(a >= delta, D, W), (w.N + 1, 1)); alt[-1] = np.where(a >= last, D, W)
    return table(score[None, None], alt[None, None], clock)


def blind_table(w, pol, mix):
    x = np.stack([np.broadcast_to(pol[i], (w.N + 1, w.A + 1, 4)) for i, _ in mix])
    k = x[..., 1:].argmax(-1) + 1
    act = 1 - x[..., W]
    return table(np.where((k == R) & (act > 0), 0., -np.inf)[None], np.where((k == R) | (act == 0), W, k)[None],
                 'since', act, [y for _, y in mix], True)


def simulate(w, tab, C, mu_t, seed, days=364, warm=56):
    """Returns cost per arriving parcel, reattempts per day / C, mean days in system (measured window)."""
    P, L = len(mu_t), 64
    g = np.random.default_rng([seed, 1])
    T = days + warm
    arr = g.poisson(np.resize(mu_t, T))
    first = np.r_[0, arr.cumsum()]
    M = first[-1]
    typ = np.searchsorted(np.cumsum([x[0] for x in w.types])[:-1], g.random(M), 'right')
    U = g.random((M, L), dtype=np.float32)                      # outcome draws tied to the parcel, shared by policies
    g2 = np.random.default_rng([seed, 2])
    grp = np.searchsorted(tab['weights'].cumsum()[:-1], g2.random(M), 'right')
    p, q, u = (np.stack([x[i] for x in w.types]) for i in (1, 2, 3))
    n, since, total, k = (np.zeros(M, int) for _ in range(4))
    live = np.empty(0, int)
    cost = used = stock = 0.
    sc, al = tab['score'], tab['alt']
    for t in range(T):
        live = np.r_[live, np.arange(first[t], first[t + 1])]
        ni, a, ty, gi = n[live], np.minimum(since[live], w.A), typ[live], grp[live]
        c = a if tab['clock'] == 'since' else np.minimum(total[live], w.A)
        s = sc[t % len(sc), gi, ni, c].copy()
        x = al[t % len(al), gi, ni, c].copy()
        if not np.isscalar(tab['act']):
            off = g2.random(len(live)) >= tab['act'][gi, ni, c]
            s[off], x[off] = -np.inf, W
        can = np.flatnonzero(s > -np.inf)
        if len(can) > C:
            tie = g2.random(len(can)) if tab['random_ties'] else live[can]
            can = can[np.lexsort((tie, -s[can]))[:C]]
        x[can] = R
        ki = k[live]
        r = np.where(ki < L, U[live, np.minimum(ki, L - 1)], g2.random(len(live)) if (ki >= L).any() else 0)
        ok = r < np.choose(x, [p[ty, ni, a], q[ty, ni, a], u[ty, ni, a], 1.])
        if t >= warm:
            cost += (np.array([0, w.cR, w.cD, w.B])[x].sum() + w.h * (~ok & (x <= R)).sum() + w.B * (~ok & (x == D)).sum())
            used += len(can); stock += len(live)
        go = ~ok & (x <= R)
        i, xi = live[go], x[go]
        n[i] += xi == R
        since[i] = np.where(xi == R, 0, since[i] + 1)
        total[i] += xi == W
        k[i] += 1
        live = i
    m = arr[warm:].sum()
    return cost / m, used / days / max(C, 1), stock / m


def demand(mu, surge):
    if not surge:
        return np.array([float(mu)])
    x = np.r_[np.full(5, 3.), np.ones(23)]                      # 28-day cycle, five days at three times the base
    return mu * x / x.mean()
