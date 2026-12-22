"""Tries to refute every stated result on random instances, then runs examples.
Usage: python analysis/single_parcel_check.py results/single_parcel"""
import json, sys
from itertools import product
import numpy as np
from single_parcel import solve, show, gap

rng = np.random.default_rng(20261221)
T = 1e-9
upper = lambda m: bool(np.all(np.diff(m.astype(int)) >= 0))   # set is {a >= a*}


def rand(N, A, mono=True):
    f = lambda: rng.uniform(0, 1) * rng.beta(*rng.uniform(.3, 3, 2), (N + 1, A + 1))
    x = [f() for _ in range(3)]
    if mono:  # non-increasing in age and in failed attempts
        x = [-np.sort(-np.maximum.accumulate(y[::-1], 0)[::-1], 1) for y in x]
        x = [np.minimum.accumulate(np.minimum.accumulate(y, 0), 1) for y in x]
    B = rng.uniform(1, 10)
    return x, dict(h=rng.uniform(.01, 2), cR=rng.uniform(0, 3), cD=rng.uniform(0, 5), B=B)


c = dict.fromkeys(['instances', 'V falls with age', 'V falls with attempts', 'return not a threshold',
                   'rows single crossing', 'single crossing but no wait threshold', 'waits after A1',
                   'rows', 'rows without wait threshold', 'price: return region shrinks',
                   'price: last-attempt region grows', 'price: earlier-attempt region grows',
                   'increasing p: intervention set not early'], 0)
for _ in range(20000):
    N, A = rng.integers(1, 4), rng.integers(3, 12)
    (p, q, u), k = rand(N, A)
    V, Q, _a = solve(p, q, u, **k)
    c['instances'] += 1
    c['V falls with age'] += bool((np.diff(V, axis=1) < -T).any())
    c['V falls with attempts'] += bool((np.diff(V, axis=0) < -T).any())
    K = Q[..., 1:].min(2)
    act = Q[..., 0] > K + T          # intervening strictly better
    act_w = Q[..., 0] >= K - T       # intervening optimal (ties allowed)
    ret = V >= k['B'] - T
    V2, Q2, _a = solve(p, q, u, **k, lam=rng.uniform(0, 3))
    c['price: return region shrinks'] += bool((ret & (V2 < k['B'] - T)).any())
    for n in range(N + 1):
        c['rows'] += 1
        c['return not a threshold'] += not upper(ret[n])
        wt = upper(act[n]) or upper(act_w[n])
        c['rows without wait threshold'] += not wt
        g = gap(K[n], p[n], k['h'])
        if upper(g <= T):
            c['rows single crossing'] += 1
            c['single crossing but no wait threshold'] += not wt
        late = p[n] <= k['h'] / (k['h'] + k['B'])
        c['waits after A1'] += bool((late & ~act_w[n]).any())
        if n < N:
            r1 = Q[n, :, 1] <= V[n] + T
            r2 = Q2[n, :, 1] < Q2[n][:, [0, 2, 3]].min(1) - T
            c['price: last-attempt region grows' if n == N - 1 else 'price: earlier-attempt region grows'] += bool((r2 & ~r1).any())
    # increasing p, constant intervention cost (one failed-attempt level, return only)
    pi = np.sort(p[:1], 1)
    _, Qi, _a = solve(pi, 0 * pi, 0 * pi, k['h'], 0, 99, k['B'])
    c['increasing p: intervention set not early'] += not upper(Qi[0, :, 0] < k['B'] - T)

# independent check of the solver: Monte Carlo of the optimal policy
err = []
for _ in range(20):
    (p, q, u), k = rand(2, 6)
    p = np.maximum(p, .02)
    V, _q, pol = solve(p, q, u, **k)
    m = 200000
    n, a, cost, live = np.zeros(m, int), np.zeros(m, int), np.zeros(m), np.arange(m)
    while len(live):
        ni, ai = n[live], a[live]
        x, r = pol[ni, ai], rng.random(len(live))
        done = x >= 2
        cost[live] += np.select([x == 1, x == 2, x == 3], [k['cR'], k['cD'] + (r >= u[ni, ai]) * k['B'], k['B']], 0.)
        fail = ~done & (r >= np.where(x == 0, p[ni, ai], q[ni, ai]))
        cost[live[fail]] += k['h']
        n[live] = ni + (x == 1)
        a[live] = np.where(x == 1, 0, np.minimum(ai + 1, 6))
        live = live[fail]
    err.append((cost.mean() - V[0, 0]) / (cost.std() / m ** .5 + 1e-12))
out = {'random_checks': c, 'monte_carlo_z_scores': [round(float(e), 2) for e in err]}

# Counterexample to a wait threshold: everything non-increasing in age, one attempt left
p = np.array([[.3, .3, .3, .05], [0, 0, 0, 0]])
q = np.array([[.9, .1, .1, .1], [0, 0, 0, 0]])
k = dict(h=.5, cR=1, cD=99, B=6)
V, Q, _a = solve(p, q, 0 * p, **k)
assert show(_a[0]) == 'RWWB'
out['counterexample'] = dict(actions=show(_a[0]), Q=np.round(Q[0], 4).tolist(), g=gap(Q[0, :, 1:].min(1), p[0], .5).round(4).tolist())

# Illustration: assumed costs (one reattempt = 1), two assumed failed-attempt levels
age = np.arange(15)
fast = np.array([.77, .52, .47, .30] + [.30] * 11)        # shape read from JD parcels that waited 1+ midnights
slow = .05 + .30 * .6 ** age                              # assumed: stalled after a failed attempt
q0, u0 = .30 + .45 * .75 ** age, .45 + .45 * .8 ** age
s = np.array([1, .8, .64])[:, None]
k = dict(h=.6, cR=1, cD=1.8, B=6)
ill = []
for name, p0 in {'JD-like': fast, 'stalled': slow}.items():
    P, Qr, U = s * p0, s * q0, s * u0
    for lam in [0, .5, 1, 1.5, 2, 3, 4]:
        V, _q, act = solve(P, Qr, U, **k, lam=lam)
        blind = min(((solve(P, Qr, U, **k, lam=lam, policy=np.repeat(np.array(b)[:, None], 15, 1))[0][0, 0], b)
                     for b in product(range(4), range(4), [0, 2, 3])))
        ill.append(dict(profile=name, price=lam, n0=show(act[0, :10]), n1=show(act[1, :10]), n2=show(act[2, :10]),
                        cost=round(V[0, 0], 3), best_age_blind=round(blind[0], 3), blind=show(blind[1]),
                        loss_pct=round(100 * (blind[0] / V[0, 0] - 1), 1)))
out['illustration'] = ill


# Hidden types: truth is a mixture; compare the belief policy with a model that resets age after a failure
def hidden(pE, pH, qE, qH, uE, uH, pi0, N, h, cR, cD, B, A=60):
    from functools import lru_cache
    mix = lambda z, e, y: (1 - z) * e + z * y
    post = lambda z, e, y: z * (1 - y) / (1 - mix(z, e, y))

    @lru_cache(None)
    def V(n, z, left):
        o = [B, cD + (1 - mix(z, uE, uH)) * B]
        if left:
            o.append((1 - mix(z, pE, pH)) * (h + V(n, post(z, pE, pH), left - 1)))
        if n < N:
            o.append(cR + (1 - mix(z, qE, qH)) * (h + V(n + 1, post(z, qE, qH), left)))
        return min(o)
    z = [pi0]
    for _ in range(A):
        z.append(post(z[-1], pE, pH))
    z = np.array(z)
    P, Qr, U = (np.tile(mix(z, *e), (N + 1, 1)) for e in [(pE, pH), (qE, qH), (uE, uH)])
    _, _q, pol = solve(P, Qr, U, h, cR, cD, B)

    def run(n, a, y):  # cost of the reset policy when the belief is really y
        x = pol[n, min(a, A)]
        if x == 3 or a > 400: return B
        if x == 2: return cD + (1 - mix(y, uE, uH)) * B
        if x == 0: return (1 - mix(y, pE, pH)) * (h + run(n, a + 1, post(y, pE, pH)))
        return cR + (1 - mix(y, qE, qH)) * (h + run(n + 1, 0, post(y, qE, qH)))
    return V(0, pi0, A), run(0, 0, pi0), [show(r[:8]) for r in pol]


hid = []
for pi0 in [.1, .3, .5, .7]:
    b, r, pol = hidden(.6, .05, .8, .15, .95, .5, pi0, 2, .6, 1, 1.8, 6)
    hid.append(dict(share_hard=pi0, belief_cost=round(b, 3), reset_cost=round(r, 3), loss_pct=round(100 * (r / b - 1), 1), reset_policy=pol))
out['hidden_types'] = hid
json.dump(out, open(sys.argv[1] + '/checks.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
