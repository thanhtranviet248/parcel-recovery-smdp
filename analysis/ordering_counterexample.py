"""Hidden types: a small instance in which a higher reattempt price makes a reattempt optimal again.

Searches instances with round numbers, then recomputes the best one in exact fractions with separate code that
enumerates every action sequence. Usage: python ordering_counterexample.py OUT.json [seconds]
"""
import json, sys, time
from fractions import Fraction as F
import numpy as np
from proof_checks import gap_types, worst

def search(sec, J, N, W, rng, best=(-1, None)):
    t, T = time.time(), np.linspace(1e-6, 6.3, 80)
    def draw():
        w = rng.integers(1, 20, J)
        return [rng.integers(0, 21, (3, J)) / 20, w / w.sum() if J > 2 else np.array([w[0], 20 - w[0]]) / 20,
                rng.integers(1, 61) / 20, rng.integers(0, 81) / 20]
    f = lambda x: worst(gap_types(x[1], *x[0], x[2], x[3], 6., T, N, W))
    while time.time() - t < sec:
        x = draw(); s = f(x)
        for _ in range(250):
            y = [x[0].copy(), x[1], x[2], x[3]]; k = rng.integers(4)
            if k < 2: y[0][rng.integers(3), rng.integers(J)] = rng.integers(0, 21) / 20
            else: z = draw(); y[k - 1 if k == 2 else 2 + rng.integers(2)] = z[1] if k == 2 else 0
            if k == 3: y[2], y[3] = (z[2], x[3]) if rng.random() < .5 else (x[2], z[3])
            v = f(y)
            if v > s: x, s = y, v
        if s > best[0]: best = (s, x)
    return best

def exact(x, N, W, n, w, price):
    """Exact best cost of each first action, by enumerating all sequences of waits (0) and reattempts (1), then the exit."""
    fr = lambda v: F(round(float(v) * 20), 20)
    (p, q, u), pi, h, cD, B = [[fr(v) for v in r] for r in x[0]], [fr(v) for v in x[1]], fr(x[2]), fr(x[3]), F(6)
    m = [a * (1 - b) ** w * (1 - c) ** n for a, b, c in zip(pi, p, q)]; m = [v / sum(m) for v in m]
    best = {}
    def go(mass, n, w, cost, first):                        # mass = share still undelivered, by type
        s = sum(mass)
        for name, c in (('return', B * s), ('collect', cD * s + B * sum(a * (1 - b) for a, b in zip(mass, u)))):
            k = first or name
            best[k] = min(best.get(k, F(10 ** 6)), cost + c)
        if w < W:
            r = [a * (1 - b) for a, b in zip(mass, p)]; go(r, n, w + 1, cost + h * sum(r), first or 'wait')
        if n < N:
            r = [a * (1 - b) for a, b in zip(mass, q)]; go(r, n + 1, w, cost + price * s + h * sum(r), first or 'reattempt')
    go(m, n, w, F(0), None)
    return best

if __name__ == '__main__':
    out, sec = {}, float(sys.argv[2]) if len(sys.argv) > 2 else 15
    for J, N, W in ((2, 1, 1), (2, 1, 3), (2, 2, 1), (2, 2, 2), (2, 2, 4), (2, 3, 4), (3, 2, 4)):
        s, x = search(sec, J, N, W, np.random.default_rng([J, N, W]))
        r = dict(violation_share_of_B=s / 6, p=x[0][0].tolist(), q=x[0][1].tolist(), u=x[0][2].tolist(), pi=x[1].tolist(), h=x[2], cD=x[3], B=6)
        if s > 1e-9 and J == 2:
            T = np.arange(1, 127) / 20; A = gap_types(x[1], *x[0], x[2], x[3], 6., T, N, W); hits = []
            for n in range(N):
                for w in range(W):
                    for i in range(len(T)):
                        if A[n, w, i] > 1e-9 and (A[n, w, i:] < -1e-9).any():
                            j = i + int(np.argmin(A[n, w, i:])); hits.append((min(A[n, w, i], -A[n, w, j]), n, w, T[i], T[j]))
            if hits:
                _, n, w, a, b = max(hits)
                r['check'] = dict(n=n, w=w, **{f'price {c:.2f}': {k: f'{v} = {float(v):.5f}' for k, v in exact(x, N, W, n, w, F(round(c * 20), 20)).items()} for c in (a, b)})
        out[f'types {J}, reattempts {N}, days {W}'] = r
        print(J, N, W, json.dumps(r, indent=1), flush=True)
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
