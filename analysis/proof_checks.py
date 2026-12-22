"""Independent numerical attack on the propositions about hidden types, the lower bound and the price ordering.

Shares no code with the other scripts. Usage: python proof_checks.py OUT.json [seconds per adversarial search] [exact | clock-K | types-K]
"""
import itertools, json, sys, time
import numpy as np
from numba import njit
from scipy.optimize import linprog

# ---------- Price ordering ----------
@njit(cache=True)
def gap_clock(p, q, u, h, cD, B, T):
    """Clock restarts. T = full prices of an attempt. Returns A[n,a,i] = cost of reattempt - cost of best other action,
    and M[n,i] = h + V(n+1,0). Chances are constant from the last tabulated day on (exact stationary tail)."""
    N, K = q.shape
    A, M = np.empty((N, K, len(T))), np.empty((N, len(T)))
    for i in range(len(T)):
        nxt = 0.
        for n in range(N, -1, -1):
            v = 0.
            for a in range(K - 1, -1, -1):
                out = min(B, cD + (1 - u[n, a]) * B)
                r = T[i] + (1 - q[n, a]) * nxt if n < N else np.inf
                if a == K - 1:                      # stay for ever costs (1-p)h/p
                    stop = min(out, r)
                    w = (1 - p[n, a]) * h / p[n, a] if p[n, a] > 0 else np.inf
                    w = min(w, (1 - p[n, a]) * (h + stop))
                else:
                    w = (1 - p[n, a]) * (h + v)
                v = min(out, r, w)
                if n < N: A[n, a, i] = r - min(out, w)
            if n > 0: M[n - 1, i] = h + v
            nxt = h + v
    return A, M

@njit(cache=True)
def gap_types(pi, p, q, u, h, cD, B, T, N, W):
    """Hidden types with constant chances per type; state = failures n and days waited w; storage ends at day W."""
    J = len(pi)
    A = np.empty((N, W, len(T)))
    V = np.empty((N + 1, W + 1))
    for i in range(len(T)):
        for n in range(N, -1, -1):
            for w in range(W, -1, -1):
                s = pq = pp = pu = 0.
                for j in range(J):
                    m = pi[j] * (1 - p[j]) ** w * (1 - q[j]) ** n
                    s += m; pp += m * p[j]; pq += m * q[j]; pu += m * u[j]
                if s <= 1e-300: s, pp, pq, pu = 1., 0., 0., 0.
                alt = min(B, cD + (1 - pu / s) * B)
                if w < W: alt = min(alt, (1 - pp / s) * (h + V[n, w + 1]))
                r = T[i] + (1 - pq / s) * (h + V[n + 1, w]) if n < N else np.inf
                V[n, w] = min(alt, r)
                if n < N and w < W: A[n, w, i] = r - alt
    return A

@njit(cache=True)
def worst(A):
    """Largest min(A(low price), -A(high price)): positive = ordering broken by that amount."""
    out = -np.inf
    for n in range(A.shape[0]):
        for a in range(A.shape[1]):
            top = -np.inf
            for i in range(A.shape[2]):
                out = max(out, min(top, -A[n, a, i])); top = max(top, A[n, a, i])
    return out

sig = lambda x: 1 / (1 + np.exp(-x))
def decode_clock(x, N, K):
    m = (N + 1) * K
    c = np.clip(1.2 * sig(x[:3 * m]) - .1, 0, 1).reshape(3, N + 1, K)
    h, cD, B = np.exp(x[3 * m:3 * m + 3]) * (.5, 1.5, 6)
    return c[0], c[1][:N], c[2], h, cD, B
def decode_types(x, J):
    c = np.clip(1.2 * sig(x[:3 * J]) - .1, 0, 1).reshape(3, J)
    pi = np.exp(x[3 * J:4 * J]); h, cD, B = np.exp(x[4 * J:4 * J + 3]) * (.5, 1.5, 6)
    return pi / pi.sum(), c[0], c[1], c[2], h, cD, B

def score(kind, x, size):
    if kind == 'clock':
        *c, h, cD, B = decode_clock(x, *size)
        return worst(gap_clock(*c, h, cD, B, np.linspace(1e-6, 1.05 * B, 80))[0]) / B
    J, N, W = size
    pi, p, q, u, h, cD, B = decode_types(x, J)
    return worst(gap_types(pi, p, q, u, h, cD, B, np.linspace(1e-6, 1.05 * B, 80), N, W)) / B

def attack(kind, seconds, rng):
    """Random starts followed by hill climbing towards a violation."""
    best, tried, starts, rnd, t0, arg = -np.inf, 0, 0, 0, time.time(), None
    while time.time() - t0 < seconds:
        size = (int(rng.integers(1, 5)), int(rng.integers(2, 9))) if kind == 'clock' else (int(rng.integers(2, 4)), int(rng.integers(1, 5)), int(rng.integers(3, 20)))
        d = 3 * (size[0] + 1) * size[1] + 3 if kind == 'clock' else 4 * size[0] + 3
        X = rng.normal(0, 2, (40, d)); X[:, -3:] *= .4
        f = [score(kind, x, size) for x in X]; tried += 40; starts += 1
        x, fx, step = X[np.argmax(f)], max(f), 1.
        for _ in range(1500):
            y = x + step * rng.normal(size=d) * (rng.random(d) < max(.15, 1 / d)); y[-3:] = np.clip(y[-3:], -2, 2)
            fy = score(kind, y, size); tried += 1
            if fy > fx: x, fx, step = y, fy, min(step * 1.3, 3)
            else: step = max(step * .985, .02)
        if fx > best: best, arg = fx, (size, x.tolist())
    return dict(instances=tried, starts=starts, worst_violation_share_of_B=best, size=arg[0], x=arg[1])

def proof_steps(rng, n=20000):
    """Each inequality used in the proof, with M from the solver and F_m built directly from its definition."""
    w = dict(M_negative=0., M_decreasing=0., M_not_concave=0., ratio=0., F_growth=0., formula=0., above_B=0.)
    for _ in range(n):
        N, K = int(rng.integers(1, 4)), int(rng.integers(2, 8))
        p, q, u = (rng.random((N + 1, K)) ** rng.uniform(.3, 3) for _ in range(3))
        h, cD, B = rng.uniform(.01, 2), rng.uniform(.1, 5), rng.uniform(.5, 15)
        T = np.linspace(.01, 1.2 * B, 25)
        A, M = gap_clock(p, q[:N], u, h, cD, B, T)
        w['M_negative'] = max(w['M_negative'], -M.min()); w['M_decreasing'] = max(w['M_decreasing'], -np.diff(M).min())
        w['M_not_concave'] = max(w['M_not_concave'], np.diff(M, 2).max())
        w['ratio'] = max(w['ratio'], np.diff(M / T).max())
        w['above_B'] = max(w['above_B'], -A[:, :, T > B].min())
        n0, a, m = int(rng.integers(N)), int(rng.integers(K)), int(rng.integers(1, 12))
        at = lambda c, d: c[n0, min(d, K - 1)]
        S, H = 1., 0.
        for d in range(m):
            S *= 1 - at(p, a + d); H += S * h
        Q, W = T + (1 - at(q, a)) * M[n0], H + S * (T + (1 - at(q, a + m)) * M[n0])
        F = Q - W; dl = S * (1 - at(q, a + m)) - (1 - at(q, a))
        w['formula'] = max(w['formula'], np.abs(F - (T * (1 - S) - dl * M[n0] - H)).max())
        lhs = F[1:] - (F[:-1] if dl <= 0 else T[1:] / T[:-1] * F[:-1])
        w['F_growth'] = max(w['F_growth'], -lhs.min())
    return dict(instances=n, largest_violation=w)

# ---------- Lower bound: joint problems solved exactly ----------
def histories(L):
    return [tuple(x) for k in range(L) for x in itertools.product('wr', repeat=k)]

def single(ch, cost, lam, L, P, N):
    """V_t(history): chances are an arbitrary function of the history, which covers restart clocks and hidden types."""
    h, cR, cD, B = cost
    V = {}
    for x in sorted(histories(L), key=len, reverse=True):
        for t in range(P):
            p, q, u = ch[x]
            go = lambda y: B if len(y) == L else V[y, (t + 1) % P]
            v = min(B, cD + (1 - u) * B, (1 - p) * (h + go(x + ('w',))))
            if x.count('r') < N: v = min(v, cR + lam[t] + (1 - q) * (h + go(x + ('r',))))
            V[x, t] = v
    return [V[(), t] for t in range(P)]

def joint(ch, cost, arr, C, L, P, N, tol=1e-9):
    """Optimal long-run cost per day of the real problem (all parcels together, hard limit C)."""
    h, cR, cD, B = cost
    leave = {x: min(B, cD + (1 - ch[x][2]) * B) for x in ch}
    def after(ps):                                   # distribution of surviving parcels
        d = {(): 1.}
        for ok, y in ps:
            e = {}
            for k, v in d.items():
                for z, w in ((k, ok), (tuple(sorted(k + (y,))), 1 - ok)):
                    if w: e[z] = e.get(z, 0) + v * w
            d = e
        return d
    idx, todo, trans = {}, [], []
    def node(t, s):
        if (t, s) not in idx: idx[t, s] = len(idx); todo.append((t, s))
        return idx[t, s]
    node(0, ()); i = 0
    while i < len(todo):
        t, s = todo[i]; i += 1
        acts = []
        for act in set(itertools.product('wrx', repeat=len(s))):
            if act.count('r') > C or any(a == 'r' and x.count('r') >= N for a, x in zip(act, s)): continue
            c, ps = 0., []
            for a, x in zip(act, s):
                if a == 'x': c += leave[x]; continue
                ok = ch[x][a == 'r']; last = len(x) == L - 1
                c += (cR if a == 'r' else 0) + (1 - ok) * (h + (B if last else 0))
                if not last: ps.append((ok, x + (a,)))
            row = {}
            for k, v in after(ps).items():
                for m, pm in enumerate(arr[(t + 1) % P]):
                    if pm:
                        j = node((t + 1) % P, tuple(sorted(k + ((),) * m))); row[j] = row.get(j, 0) + v * pm
            acts.append((c, row))
        trans.append(acts)
    n = len(idx)
    # flat arrays; damped relative value iteration gives certified two-sided bounds
    c = np.array([a[0] for A in trans for a in A]); st = np.r_[0, np.cumsum([len(A) for A in trans])]
    from scipy.sparse import csr_matrix
    rc = [(i, j, v) for i, a in enumerate(a for A in trans for a in A) for j, v in a[1].items()]
    r, k, v = map(np.array, zip(*rc)); Pm = csr_matrix((v, (r, k)), (len(c), n))
    V = np.zeros(n)
    for _ in range(20000):
        d = np.minimum.reduceat(c + Pm @ V, st[:-1]) - V
        if np.ptp(d) < tol: break
        V = V + .7 * d; V -= V[0]
    return d.min(), d.max(), n

def bound_checks(rng, n):
    slack, tight, sizes, broken = [], [], [], 0
    for i in range(n):
        L, P, N, C = int(rng.integers(2, 4)), int(rng.integers(1, 4)), int(rng.integers(1, 3)), 1
        kind = i % 3
        H = histories(L)
        if kind == 0: ch = {x: tuple(rng.random(3)) for x in H}                            # arbitrary history dependence
        elif kind == 1:                                                                    # clock restarts
            tab = rng.random((3, N + 1, L)) ** rng.uniform(.4, 2.5)
            ch = {}
            for x in H:
                k = x.count('r'); a = len(x) - 1 - max([j for j, z in enumerate(x) if z == 'r'], default=-1)
                ch[x] = tuple(tab[:, min(k, N), a])
        else:                                                                              # hidden types
            pi, c = rng.random(), rng.random((3, 2))
            ch = {}
            for x in H:
                k = x.count('r'); g = np.array([1 - pi, pi]) * (1 - c[0]) ** (len(x) - k) * (1 - c[1]) ** k; g /= g.sum()
                ch[x] = tuple(c @ g)
        cost = (rng.uniform(.05, 1.5), rng.uniform(.2, 1.5), rng.uniform(.3, 4), rng.uniform(2, 15))
        arr = [rng.dirichlet([1, 1, 1]) for _ in range(P)]
        mu = [a @ [0, 1, 2] for a in arr]
        lo, hi, size = joint(ch, cost, arr, C, L, P, N)
        val = lambda lam: (np.dot(mu, single(ch, cost, lam, L, P, N)) - C * sum(lam)) / P
        best = -np.inf; lam = np.zeros(P)
        for k in range(60):                                                                # random prices, then local search
            x = np.zeros(P) if k == 0 else rng.uniform(0, cost[3], P) if k < 25 else np.maximum(0, lam + rng.normal(0, .15 * cost[3] * .93 ** (k - 25), P)) * (rng.random(P) > .05)
            f = val(x); broken += f > hi + 1e-7; slack.append((hi - f) / hi)
            if f > best: best, lam = f, x
        tight.append((hi - best) / hi); sizes.append(size)
    return dict(problems=n, price_vectors=len(slack), bound_above_optimum=int(broken), smallest_gap=min(slack),
                gap_at_best_price=dict(median=float(np.median(tight)), p90=float(np.quantile(tight, .9)), max=max(tight)), largest_joint_problem=max(sizes))

# ---------- Hidden types: the return region is a threshold in the belief ----------
def belief_checks(rng, n=3000):
    """Minimum over all action sequences, for each belief, by brute force and by the recursion."""
    bad = dict(recursion_vs_sequences=0., easy_costs_more=0., decreasing=0., not_concave=0., not_threshold=0)
    pi = np.linspace(0, 1, 41)
    for _ in range(n):
        L, N = int(rng.integers(2, 6)), int(rng.integers(1, 3))
        c = np.sort(rng.random((3, 2)), 1)[:, ::-1]                                        # column 0 easy, 1 hard; easy at least as good
        h, cR, cD, B = rng.uniform(.05, 1.5), rng.uniform(.1, 1.5), rng.uniform(.1, 4), rng.uniform(1, 12)
        cost = []
        for k in range(L + 1):
            for x in itertools.product('wr', repeat=k):
                if x.count('r') > N: continue
                for end in 'xb':
                    e = np.zeros(2); s = np.ones(2)
                    for a in x:
                        if a == 'r': e += s * cR
                        s = s * (1 - c[1 if a == 'r' else 0]); e += s * h
                    cost.append(e + s * (B if end == 'b' else cD + (1 - c[2]) * B))
        cost = np.array(cost)
        bad['easy_costs_more'] = max(bad['easy_costs_more'], (cost[:, 0] - cost[:, 1]).max())
        V = (np.outer(1 - pi, cost[:, 0]) + np.outer(pi, cost[:, 1])).min(1)
        def rec(b, k, m):
            v = min(B, cD + (1 - (1 - b) * c[2, 0] - b * c[2, 1]) * B)
            if k < L:
                for a in (0, 1):
                    if a and m == N: continue
                    s = (1 - b) * (1 - c[a, 0]) + b * (1 - c[a, 1])
                    v = min(v, a * cR + s * (h + rec(b * (1 - c[a, 1]) / s if s else 0, k + 1, m + a)))
            return v
        j = int(rng.integers(41)); bad['recursion_vs_sequences'] = max(bad['recursion_vs_sequences'], abs(rec(pi[j], 0, 0) - V[j]))
        bad['decreasing'] = max(bad['decreasing'], -np.diff(V).min()); bad['not_concave'] = max(bad['not_concave'], np.diff(V, 2).max())
        ret = V > B - 1e-10; bad['not_threshold'] += int((np.diff(ret.astype(int)) < 0).any())
    return dict(instances=n, **bad)

if __name__ == '__main__':
    rng, sec, res = np.random.default_rng([20261221, int(sys.argv[4]) if len(sys.argv) > 4 else 0]), float(sys.argv[2]) if len(sys.argv) > 2 else 600, {}
    def put(k, v):
        res[k] = v; json.dump(res, open(sys.argv[1], 'w'), indent=1, default=float); print(k, {a: b for a, b in v.items() if a != 'x'}, flush=True)
    part = sys.argv[3] if len(sys.argv) > 3 else 'all'
    if part in ('all', 'exact'):
        put('ordering_proof_steps', proof_steps(rng)); put('belief', belief_checks(rng)); put('bound', bound_checks(rng, 400))
    for kind, name in (('clock', 'restart_clock'), ('types', 'hidden_types')):
        if part in ('all', kind) or part.startswith(kind + '-'):
            put('ordering_attack_' + name, attack(kind, sec, np.random.default_rng([20261221, *map(ord, part)])))
