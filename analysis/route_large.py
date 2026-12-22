"""Delivery problem of route_exact.py with dozens of zones: simulator, day optimiser, simple rules, lower bound.

A zone state lists, for each age slot g = 0..L-1, the parcel there (0 = none, else index of (n, a) + 1).
A zone action gives per slot 0 wait, 1 reattempt, 2 exit (0 when empty).
"""
from itertools import product
import numpy as np
from numba import njit

N, L = 2, 4

def slots(L=L):
    s = [[(0, 0)]]
    for g in range(1, L):
        s.append(sorted({(n, a + 1) for n, a in s[-1]} | {(n + 1, 0) for n, a in s[-1] if n < N}))
    return s

class Table:
    """Zone states, actions, costs and transitions; the same for every zone apart from arrivals."""
    def __init__(s, p, q, u, h, cR, cD, B, L=L):
        sl = s.sl = slots(L); s.L = L
        exit_ = np.minimum(cD + (1 - u) * B, B)
        K = max(map(len, sl)) + 1
        s.ok = np.zeros((L, K, 2)); s.nxt = np.zeros((L, K, 2), np.int64); s.ex = np.zeros((L, K))
        s.can = np.zeros((L, K), np.bool_)
        for g in range(L):
            for i, (n, a) in enumerate(sl[g]):
                s.ok[g, i + 1] = p[n, a], q[n, a] if n < N else 0; s.ex[g, i + 1] = exit_[n, a]; s.can[g, i + 1] = n < N
                if g < L - 1:
                    s.nxt[g, i + 1] = sl[g + 1].index((n, a + 1)) + 1, sl[g + 1].index((n + 1, 0)) + 1 if n < N else 0
        s.h, s.B, s.cR = h, B, cR
        s.states = np.array(list(product(*[range(len(x) + 1) for x in sl])))
        s.mult = np.array([int(np.prod([len(x) + 1 for x in sl[g + 1:]])) for g in range(L)])
        S, acts, start, cost, k, P, tail = s.states, [], [0], [], [], [], int(np.prod([len(x) + 1 for x in sl[1:]]))
        for st in S:
            for act in product(*[[0] if c == 0 else [0, 1, 2] if s.can[g, c] else [0, 2] for g, c in enumerate(st)]):
                c0, dist = 0., {0: 1.}
                for g, (c, x) in enumerate(zip(st, act)):
                    if not c: continue
                    if x == 2: c0 += s.ex[g, c]; continue
                    ok = s.ok[g, c, x]
                    c0 += cR * x + (1 - ok) * (h + (B if g == L - 1 else 0))
                    if g < L - 1:
                        add = s.nxt[g, c, x] * s.mult[g + 1]
                        d2 = {}
                        for d, w in dist.items():
                            d2[d] = d2.get(d, 0) + w * ok; d2[d + add] = d2.get(d + add, 0) + w * (1 - ok)
                        dist = d2
                row = np.zeros(tail)
                for d, w in dist.items(): row[d] += w
                acts.append(act); cost.append(c0); k.append(sum(x == 1 for x in act)); P.append(row)
            start.append(len(acts))
        s.acts, s.start, s.cost, s.k, s.P, s.tail = np.array(acts), np.array(start), np.array(cost), np.array(k), np.array(P), tail

    def future(s, V, rho):
        """Expected next value for every state-action (rows) and zone (columns); V[state, zone]."""
        return s.P @ (rho * V[s.tail:] + (1 - rho) * V[:s.tail])

    def solve(s, rho, fee, lam, cap=99):
        """Each zone alone, a visit costs fee[z] and a stop lam. Returns cost a day, values, chosen actions."""
        r = s.cost[:, None] + np.outer(s.k > 0, fee) + np.outer(s.k, np.broadcast_to(lam, len(rho))) + 1e6 * (s.k > cap)[:, None]
        V = np.zeros((len(s.states), len(rho)))
        while True:
            Q = r + s.future(V, rho); new = np.minimum.reduceat(Q, s.start[:-1]); d = new - V
            V = new - new[0]
            if np.ptp(d, axis=0).max() < 1e-10: break
        pol = np.array([a + Q[a:b].argmin(0) for a, b in zip(s.start[:-1], s.start[1:])])
        return d.mean(0), V, pol

    def visits(s, rho, pol):
        """Average cost, visits and stops a day of a policy in each zone."""
        Z = np.arange(len(rho)); x = np.zeros((len(s.states), len(rho))); x[0] = 1
        P = s.P[pol.T]                                # zone, state, next
        for _ in range(500):
            tail = np.einsum('zsn,sz->nz', P, x, optimize=True)
            old, x = x, np.concatenate([tail * (1 - rho), tail * rho])
            if abs(x - old).max() < 1e-13: break
        return tuple((x * f[pol]).sum(0) for f in (s.cost, (s.k > 0).astype(float), s.k.astype(float)))

    def options(s, Q):
        """Best action value for each zone, state and number of stops j = 0..L, and the action. Q[action, zone]."""
        m = np.full((Q.shape[1], len(s.states), s.L + 1), np.inf); arg = np.zeros(m.shape, np.int64)
        for i, (a, b) in enumerate(zip(s.start[:-1], s.start[1:])):
            for j in range(s.L + 1):
                w = a + np.flatnonzero(s.k[a:b] == j)
                if len(w): x = Q[w].argmin(0); m[:, i, j] = Q[w[x], np.arange(Q.shape[1])]; arg[:, i, j] = w[x]
        return m, arg

# ---------- the day's tour. D includes the depot as last index ----------
@njit(cache=True)
def length(D, t, n):
    if n == 0: return 0.
    dep = len(D) - 1; s = D[dep, t[0]] + D[t[n - 1], dep]
    for i in range(n - 1): s += D[t[i], t[i + 1]]
    return s

@njit(cache=True)
def polish(D, t, n):
    """2-opt and moving segments of up to 3 stops, until no gain."""
    dep = len(D) - 1; r = np.empty(n + 2, np.int64); r[0] = r[n + 1] = dep; r[1:n + 1] = t[:n]
    better = True
    while better:
        better = False
        for i in range(1, n):
            for j in range(i + 1, n + 1):
                if D[r[i - 1], r[j]] + D[r[i], r[j + 1]] < D[r[i - 1], r[i]] + D[r[j], r[j + 1]] - 1e-10:
                    r[i:j + 1] = r[i:j + 1][::-1].copy(); better = True
        for m in range(1, min(4, n)):
            for i in range(1, n - m + 2):
                a, b = r[i], r[i + m - 1]
                save = D[r[i - 1], a] + D[b, r[i + m]] - D[r[i - 1], r[i + m]]
                if save < 1e-10: continue
                best, bj, rev = save - 1e-10, -1, False
                for j in range(0, n + 1):
                    if i - 1 <= j <= i + m - 1: continue
                    x, y = r[j], r[j + 1]; c = -D[x, y]
                    if c + D[x, a] + D[b, y] < best: best, bj, rev = c + D[x, a] + D[b, y], j, False
                    if c + D[x, b] + D[a, y] < best: best, bj, rev = c + D[x, b] + D[a, y], j, True
                if bj >= 0:
                    seg = r[i:i + m].copy()
                    if rev: seg = seg[::-1].copy()
                    rest = np.concatenate((r[:i], r[i + m:])); at = bj + 1 if bj < i else bj + 1 - m
                    r = np.concatenate((rest[:at], seg, rest[at:])); better = True
    t[:n] = r[1:n + 1]

@njit(cache=True)
def pick(D, order, n, gain, out):
    """Best subset of a given order: shortest path from depot to depot, minus gains. Returns size and value."""
    dep = len(D) - 1; f = np.empty(n); prev = np.empty(n, np.int64); best, last = 0., -1
    for i in range(n):
        z = order[i]; f[i], prev[i] = D[dep, z], -1
        for j in range(i):
            v = f[j] + D[order[j], z]
            if v < f[i]: f[i], prev[i] = v, j
        f[i] -= gain[z]
        if f[i] + D[z, dep] < best - 1e-12: best, last = f[i] + D[z, dep], i
    k, i = 0, last
    while i >= 0: out[k] = order[i]; k += 1; i = prev[i]
    out[:k] = out[:k][::-1].copy()
    return k, best

@njit(cache=True)
def collect(D, master, gain, t):
    """Heuristic for max gains minus tour length. master = good tour through all zones."""
    Z = len(master); cand = np.empty(Z, np.int64); c = 0
    for z in master:
        if gain[z] > 0: cand[c] = z; c += 1
    n, best = pick(D, cand, c, gain, t)
    new, inn = np.empty(Z, np.int64), np.empty(Z, np.bool_)
    for _ in range(6):
        order = t.copy(); m = n
        if m > 2: polish(D, order, m)
        inn[:] = False
        for i in range(m): inn[order[i]] = True
        for i in range(c):                                           # put the others at their cheapest place
            z = cand[i]
            if inn[z]: continue
            b, bj, dep = np.inf, 0, len(D) - 1
            for j in range(m + 1):
                x = order[j - 1] if j else dep; y = order[j] if j < m else dep
                v = D[x, z] + D[z, y] - D[x, y]
                if v < b: b, bj = v, j
            order[bj + 1:m + 1] = order[bj:m].copy(); order[bj] = z; m += 1
        k, v = pick(D, order, m, gain, new)
        if v < best - 1e-10: best, n = v, k; t[:k] = new[:k]
        else: break
    return n, best

@njit(cache=True)
def day(D, master, m, C, t, J):
    """Choose the number of stops J[z] in each zone and the tour t. m[z, j] = value with j stops, tour excluded."""
    Z, M = m.shape; gain = np.empty(Z); jb = np.empty(Z, np.int64); bt = np.empty(Z, np.int64)
    lo, hi, best, bn = 0., -1., np.inf, 0
    J[:] = 0
    for it in range(12):
        mu = lo if it == 0 else (max(1., 2 * lo) if hi < 0 else (lo + hi) / 2)
        for z in range(Z):
            b, jb[z] = np.inf, 0
            for j in range(1, M):
                v = m[z, j] + mu * j
                if v < b: b, jb[z] = v, j
            gain[z] = m[z, 0] - b
        n, _ = collect(D, master, gain, bt)
        k = 0
        for i in range(n): k += jb[bt[i]]
        if k <= C:
            v = length(D, bt, n)
            for i in range(n): v += m[bt[i], jb[bt[i]]] - m[bt[i], 0]
            if v < best - 1e-12:
                best, bn = v, n; t[:n] = bt[:n]; J[:] = 0
                for i in range(n): J[bt[i]] = jb[bt[i]]
            hi = mu
            if it == 0 or k == C: break
        else: lo = mu
    left = C
    for z in range(Z): left -= J[z]
    while left > 0:                                                  # use slots that are still free
        b, bz, bj, bp = -1e-10, -1, 0, 0
        for z in range(Z):
            e, p = 0., 0
            if J[z] == 0:
                if m[z, 0] - m[z, 1:].min() < 0: continue
                e = np.inf
                for i in range(bn + 1):
                    x = t[i - 1] if i else len(D) - 1; y = t[i] if i < bn else len(D) - 1
                    v = D[x, z] + D[z, y] - D[x, y]
                    if v < e: e, p = v, i
            for j in range(J[z] + 1, min(M, J[z] + left + 1)):
                v = m[z, j] - m[z, J[z]] + e
                if v < b: b, bz, bj, bp = v, z, j, p
        if bz < 0: break
        if J[bz] == 0: t[bp + 1:bn + 1] = t[bp:bn].copy(); t[bp] = bz; bn += 1
        left -= bj - J[bz]; J[bz] = bj
    if bn > 2: polish(D, t, bn)
    return bn

@njit(cache=True)
def simulate(D, master, C, real, m, arg, cost, acts, states, mult, ok, nxt, rho, U, S0, warm):
    """Average cost a day on each path. m, arg: options per zone and state. real: 0 = choose with zero tour cost."""
    E, T, Z, L1 = U.shape; Lz = L1 - 1; out = np.zeros(E); tl = np.zeros(E); ns = np.zeros(E); S = S0.copy()
    t, J, md = np.empty(Z, np.int64), np.empty(Z, np.int64), np.empty((Z, m.shape[2])); D0 = D * real
    for e in range(E):
        for d in range(T):
            for z in range(Z): md[z] = m[z, S[e, z]]
            n = day(D0, master, md, C, t, J)
            if real == 0 and n:
                n = 0
                for z in master:
                    if J[z] > 0: t[n] = z; n += 1
                polish(D, t, n)
            c = length(D, t, n)
            if d >= warm: out[e] += c; tl[e] += c; ns[e] += n
            for z in range(Z):
                a = arg[z, S[e, z], J[z]]; st = states[S[e, z]]; x = 0
                if d >= warm: out[e] += cost[a]
                for g in range(Lz - 1):
                    if st[g] and acts[a, g] < 2 and U[e, d, z, g] >= ok[g, st[g], acts[a, g]]:
                        x += nxt[g, st[g], acts[a, g]] * mult[g + 1]
                S[e, z] = x + (mult[0] if U[e, d, z, Lz] < rho[z] else 0)
    n = T - warm
    return out / n, tl / n, ns / n, S

def chances(p0, pf, dp, q0, qf, dq, u0, uf, du, s, L=L):
    a, m = np.arange(L + 1), (s ** np.arange(N + 1))[:, None]
    return [m * (f + d * r ** a) for f, d, r in [(pf, p0, dp), (qf, q0, dq), (uf, u0, du)]]

def full_tour(D, g=None, tries=20):
    g = g or np.random.default_rng(0); Z = len(D) - 1; best = None
    for _ in range(tries):
        t = g.permutation(Z).astype(np.int64)
        if Z > 2: polish(D, t, Z)
        if best is None or length(D, t, Z) < best[0]: best = length(D, t, Z), t
    return best

class Problem:
    def __init__(s, xy, scale, rho, C, ch, h, cD, B, cR=1., L=L):
        s.xy, s.rho, s.C, s.Z = np.asarray(xy, float), np.asarray(rho, float), int(C), len(rho)
        pts = np.vstack([s.xy, [0, 0]]); s.D = scale * np.linalg.norm(pts[:, None] - pts[None], axis=2)
        s.par = dict(h=h, cD=cD, B=B, cR=cR); s.tab = Table(*chances(*ch, L=L), h, cR, cD, B, L)
        s.full, s.master = full_tour(s.D)
        t = np.r_[s.Z, s.master, s.Z]; s.insert = np.empty(s.Z)
        s.insert[t[1:-1]] = s.D[t[:-2], t[1:-1]] + s.D[t[1:-1], t[2:]] - s.D[t[:-2], t[2:]]

    def noise(s, paths, days, seed): return np.random.default_rng([99, seed]).random((paths, days, s.Z, s.tab.L + 1), np.float32)

    def run(s, V, U, warm=10, real=1., per=0., S0=None):
        """Simulate the rule that values tomorrow by V[state, zone]."""
        tb = s.tab; Q = tb.cost[:, None] + per * tb.k[:, None] + tb.future(V, s.rho)
        m, arg = tb.options(Q)
        S0 = np.zeros((len(U), s.Z), np.int64) if S0 is None else S0
        return simulate(s.D, s.master, s.C, real, m, arg, tb.cost, tb.acts, tb.states, tb.mult, tb.ok, tb.nxt, s.rho, U, S0, warm)

    GRID = (0, .3, .6, 1, 1.5, 2.5, 4)
    def settings(s, dual=None):
        """Name -> list of (label, V, real, per)."""
        z0 = np.zeros(s.Z); v = {f: s.tab.solve(s.rho, z0, f)[1] for f in s.GRID}
        out = {'myopic': [('', np.zeros((len(s.tab.states), s.Z)), 1., 0.)], 'blind': [(f, v[f], 0., f) for f in s.GRID], 'true tour': [(f, v[f], 1., 0.) for f in s.GRID],
               'zone tuned': [((a, l), s.tab.solve(s.rho, a * s.insert, l)[1], 1., 0.) for a in (.25, .5, .75) for l in (0, .5, 1.5)]}
        if dual is not None: out['zone bound'] = [('', s.tab.solve(s.rho, *dual)[1], 1., 0.)]
        return out

def draw(i, Z):
    g = np.random.default_rng([11, Z, i]); U = g.uniform
    if i % 2:
        k = g.integers(3, 7); c = U(-1, 1, (k, 2)); xy = c[g.integers(k, size=Z)] + .15 * g.normal(size=(Z, 2))
    else: xy = U(-1, 1, (Z, 2))
    pf, qf, uf = U(0, .15), U(.05, .5), U(.1, .5); kappa = float(np.exp(U(np.log(.15), np.log(2))))
    k = dict(xy=xy, rho=U(.3, 1, Z), C=int(np.ceil(U(.2, 1) * Z)), h=U(.1, 1.2), cD=U(1, 4), B=U(4, 15),
             ch=(U(0, .4), pf, U(.2, .95), U(.1, .9 - qf), qf, U(.2, .95), U(0, .9 - uf), uf, U(.2, .95), U(.6, 1)))
    pts = np.vstack([xy, [0, 0]])
    return dict(k, scale=kappa * Z / full_tour(np.linalg.norm(pts[:, None] - pts[None], axis=2))[0]), kappa

# ---------- lower bound ----------
def bound(s, tol=1e-4, limit=300, log=False):
    """Column generation over zone policies with a tour relaxation and subtour cuts. Returns bound, fees, price."""
    import highspy
    from scipy.sparse.csgraph import maximum_flow
    from scipy.sparse import csr_matrix
    Z, D, tb = s.Z, s.D, s.tab; inf = highspy.kHighsInf
    ed = [(i, j) for i in range(Z + 1) for j in range(i + 1, Z + 1)]; ne = len(ed); eid = {e: i for i, e in enumerate(ed)}
    H = highspy.Highs(); H.setOptionValue('output_flag', False)
    # variables: y[0..Z-1] visit share, y0 = depot share, x[e], then policy columns
    for z in range(Z + 1): H.addVar(0., 1.)
    for i, j in ed: H.addVar(0., 2.)
    for k, (i, j) in enumerate(ed): H.changeColCost(Z + 1 + k, D[i, j])
    for z in range(Z): H.addRow(-inf, 0., 1, np.array([z]), np.array([-1.]))        # visits <= y
    H.addRow(-inf, float(s.C), 0, np.array([], np.int64), np.array([]))              # stops
    for z in range(Z): H.addRow(1., 1., 0, np.array([], np.int64), np.array([]))     # one policy per zone
    for z in range(Z + 1):                                                          # degree = 2 y
        inc = [Z + 1 + eid[min(z, j), max(z, j)] for j in range(Z + 1) if j != z]
        H.addRow(0., 0., len(inc) + 1, np.array([z] + inc), np.array([-2.] + [1.] * len(inc)))
    H.addRow(-inf, float(s.C), Z, np.arange(Z), np.ones(Z))                          # at most C zones a day
    for z in range(Z): H.addRow(-inf, 0., 2, np.array([z, Z]), np.array([1., -1.])); H.addRow(-inf, 0., 2, np.array([Z + 1 + eid[z, Z], z]), np.array([1., -2.]))
    base = 2 * Z + 1
    def add(fee, lam):
        g, V, pol = tb.solve(s.rho, fee, lam, s.C); c, v, k = tb.visits(s.rho, pol)
        for z in range(Z): H.addCol(c[z], 0., inf, 3, np.array([z, Z, Z + 1 + z]), np.array([v[z], k[z], 1.]))
        return g
    add(np.full(Z, 1e5), 0.)
    for a in (0, .5, 1, 2):
        for l in (0, 1.): add(a * s.insert, l)
    best, arg, cuts = -np.inf, None, 0
    for it in range(limit):
        H.run(); sol = H.getSolution(); obj = H.getInfo().objective_function_value
        x, dual = np.array(sol.col_value), np.array(sol.row_dual)
        fee, lam = np.maximum(-dual[:Z], 0), max(-dual[Z], 0.); conv = dual[Z + 1:2 * Z + 1]
        g = add(fee, lam); lb = obj + np.minimum(g - conv, 0).sum()
        # separate: for each z, the flow from depot to z must reach 2 y_z
        W = np.zeros((Z + 1, Z + 1)); w = x[Z + 1:Z + 1 + ne]
        for k in np.flatnonzero(w > 1e-9): i, j = ed[k]; W[i, j] = W[j, i] = w[k]
        G = csr_matrix((W * 1e6).round().astype(np.int32)); new, seen = 0, set()
        for z in range(Z):
            if x[z] < 1e-5: continue
            f = maximum_flow(G, Z, z)
            if f.flow_value < 2e6 * x[z] - 2e3:
                R = (G - f.flow).toarray(); r = np.zeros(Z + 1, bool); r[Z] = True; st = [Z]
                while st:
                    i = st.pop()
                    for j in np.flatnonzero((R[i] > 0) & ~r): r[j] = True; st.append(j)
                Sx = frozenset(np.flatnonzero(~r))
                if (Sx, z) in seen: continue
                seen.add((Sx, z)); cr = [Z + 1 + k for k, (i, j) in enumerate(ed) if (i in Sx) != (j in Sx)]
                H.addRow(0., inf, len(cr) + 1, np.array([z] + cr), np.array([-2.] + [1.] * len(cr))); new += 1
        cuts += new
        if lb > best: best, arg = lb, (fee, lam)
        if log: print(it, round(obj, 4), round(lb, 4), cuts)
        if new == 0 and obj - lb < tol * abs(obj): break
    return dict(bound=float(best), fee=arg[0].tolist(), price=float(arg[1]), rounds=it + 1, cuts=cuts, closed=bool(new == 0 and obj - lb < tol * abs(obj)))

# ---------- one improvement step by simulation ----------
def rollout(s, sets, base, U, seed, warm=10, scen=48, look=5):
    """Every day, try the decisions of all settings; keep the one with the lowest simulated cost over `look` days,
    continuing with setting `base` and its values. sets: list of (label, V, real, per)."""
    tb, g = s.tab, np.random.default_rng([5, seed]); E, T = U.shape[:2]; zz = np.arange(s.Z)
    opts = [(*tb.options(tb.cost[:, None] + pe * tb.k[:, None] + tb.future(V, s.rho)), re) for _, V, re, pe in sets]
    mb, ab, V = opts[base][0], opts[base][1], sets[base][1]; t, J = np.empty(s.Z, np.int64), np.empty(s.Z, np.int64)
    out = np.zeros(E); S = np.zeros((E, s.Z), np.int64); changed = 0
    def step(st, a, u):
        x = np.where(u[..., tb.L] < s.rho, tb.mult[0], 0)
        for h in range(tb.L - 1):
            c, act = tb.states[st][..., h], tb.acts[a][..., h]; go = (c > 0) & (act < 2); act = np.minimum(act, 1)
            x = x + np.where(go & (u[..., h] >= tb.ok[h, c, act]), tb.nxt[h, c, act] * tb.mult[h + 1], 0)
        return x
    for e in range(E):
        for d in range(T):
            cand = {}
            for i, (m, arg, re) in enumerate(opts):
                n = day(s.D * re, s.master, m[zz, S[e]], s.C, t, J); a = arg[zz, S[e], J]
                if re == 0:
                    n = 0
                    for z in s.master:
                        if J[z]: t[n] = z; n += 1
                    polish(s.D, t, n)
                c = length(s.D, t, n) + tb.cost[a].sum(); key = a.tobytes()
                if key not in cand or cand[key][0] > c: cand[key] = (c, a, cand[key][2] if key in cand else i == base)
                elif i == base: cand[key] = (*cand[key][:2], True)
            L_ = list(cand.values()); pickd = 0
            if len(L_) > 1:
                u = np.repeat(g.random((1, scen, look + 1, s.Z, tb.L + 1), np.float32), len(L_), 0).reshape(-1, look + 1, s.Z, tb.L + 1)
                A = np.repeat(np.array([x[1] for x in L_]), scen, 0); s1 = step(np.broadcast_to(S[e], A.shape), A, u[:, 0])
                c, _, _, S2 = simulate(s.D, s.master, s.C, sets[base][2], mb, ab, tb.cost, tb.acts, tb.states, tb.mult, tb.ok, tb.nxt, s.rho, u[:, 1:], s1, 0)
                tot = (c * look + V[S2, zz].sum(1)).reshape(len(L_), scen).mean(1) + [x[0] for x in L_]
                pickd = int(np.argmin(tot)); changed += not L_[pickd][2]
            c, a, _ = L_[pickd]
            if d >= warm: out[e] += c
            S[e] = step(S[e], a, U[e, d])
    return out / (T - warm), changed / (E * T)
