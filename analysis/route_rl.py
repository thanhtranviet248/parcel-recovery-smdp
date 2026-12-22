"""Deep reinforcement learning (PPO) for the delivery problem of route_large.py. One training run per call.

Arms. A: network corrects the values of the best simple rule; B: network gives these values from nothing;
in both the day optimiser of route_large chooses the stops. C: network chooses wait / reattempt / exit per parcel.
The network is shared by the zones; zones exchange messages with their neighbours. Cost is split by zone.
Usage: OUT.json Z i ARM SEED [updates]     (Z = 3: the exact three-zone problems)
"""
import sys, json, time, os
import numpy as np, torch, torch.nn as nn
import route_large as r
from route_large_run import tune
from numba import njit

@njit(cache=True)
def shares(D, t, n, out):
    """Tour length split over its stops in proportion to what each stop adds."""
    out[:] = 0; dep = len(D) - 1
    if n == 0: return 0.
    tot = 0.
    for i in range(n):
        a = t[i - 1] if i else dep; b = t[i + 1] if i < n - 1 else dep
        out[t[i]] = D[a, t[i]] + D[t[i], b] - D[a, b] + 1e-6 * D[dep, t[i]] + 1e-9; tot += out[t[i]]
    c = r.length(D, t, n)
    for i in range(n): out[t[i]] *= c / tot
    return c

@njit(cache=True)
def act_opt(D, master, C, Q, S, start, k, M):
    """A and B: Q[env, zone, row] = value of each action row (row = position within the state's actions)."""
    E, Z = S.shape; A = np.empty((E, Z), np.int64); T = np.empty((E, Z)); m = np.empty((Z, M + 1)); g = np.empty((Z, M + 1), np.int64)
    t, J, sh = np.empty(Z, np.int64), np.empty(Z, np.int64), np.empty(Z)
    for e in range(E):
        m[:] = np.inf
        for z in range(Z):
            for i in range(start[S[e, z]], start[S[e, z] + 1]):
                v = Q[e, z, i - start[S[e, z]]]
                if v < m[z, k[i]]: m[z, k[i]] = v; g[z, k[i]] = i
        n = r.day(D, master, m, C, t, J); shares(D, t, n, sh); T[e] = sh
        for z in range(Z): A[e, z] = g[z, J[z]]
    return A, T

@njit(cache=True)
def act_dir(D, master, C, X, score, can):
    """C: X[env, zone, slot] sampled actions; keep the C reattempts with the best score, the rest wait. Then a tour."""
    E, Z, L = X.shape; T = np.empty((E, Z)); t, sh, inn = np.empty(Z, np.int64), np.empty(Z), np.empty(Z, np.bool_)
    for e in range(E):
        w = np.array([z * L + g for z in range(Z) for g in range(L) if X[e, z, g] == 1])
        if len(w) > C:
            s = np.array([-score[e, i // L, i % L] for i in w])
            for i in w[np.argsort(s)[C:]]: X[e, i // L, i % L] = 0
        n = 0
        for z in master:
            if (X[e, z] == 1).any(): t[n] = z; n += 1
        if n > 1: r.polish(D, t, n)
        shares(D, t, n, sh); T[e] = sh
    return T

class Net(nn.Module):
    def __init__(s, nf, out, W, hid=64):
        super().__init__(); s.W = W; s.inp = nn.Linear(nf, hid)
        s.msg = nn.ModuleList([nn.Linear(3 * hid, hid) for _ in range(2)]); s.out = nn.Linear(hid, out)
        nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, x):
        h = torch.tanh(s.inp(x))
        for l in s.msg: h = h + torch.tanh(l(torch.cat([h, torch.einsum('yz,ezh->eyh', s.W, h), h.mean(1, keepdim=True).expand_as(h)], -1)))
        return s.out(h)

class Env:
    def __init__(s, p, E, seed):
        s.p, s.g, s.S = p, np.random.default_rng([21, seed]), np.zeros((E, p.Z), np.int64)
    def step(s, a, u=None):
        tb = s.p.tab; u = s.g.random((*s.S.shape, tb.L + 1), np.float32) if u is None else u
        x = np.where(u[..., tb.L] < s.p.rho, tb.mult[0], 0)
        for h in range(tb.L - 1):
            c, act = tb.states[s.S][..., h], tb.acts[a][..., h]; go = (c > 0) & (act < 2); act = np.minimum(act, 1)
            x = x + np.where(go & (u[..., h] >= tb.ok[h, c, act]), tb.nxt[h, c, act] * tb.mult[h + 1], 0)
        s.S = x

class Agent:
    def __init__(s, p, arm, seed, V=None):
        torch.manual_seed(seed); s.p, s.arm = p, arm; tb = s.tb = p.tab; Z, L = p.Z, tb.L; s.L = L
        d = p.D / (np.sort(p.D[:Z, :Z], 1)[:, min(4, Z - 1)].mean() + 1e-9); K = np.exp(-d[:Z, :Z]); np.fill_diagonal(K, 0)
        s.near = torch.tensor(np.exp(-d[:Z, :Z] ** 2), dtype=torch.float32); s.near = s.near / s.near.sum(1, keepdim=True)
        iso = np.sort(p.D[:Z, :Z], 1)[:, min(3, Z - 1)]; q = max(map(len, tb.sl)) + 1
        sc = p.D.max(); fix = np.c_[p.xy / (abs(p.xy).max() + 1e-9), p.D[:Z, Z] / sc, p.rho, iso / sc, p.insert / sc]
        s.fix = torch.tensor(fix, dtype=torch.float32)
        onehot = np.concatenate([np.eye(q)[tb.states[:, g]][:, 1:len(tb.sl[g]) + 1] for g in range(L)], 1)
        s.one = torch.tensor(onehot, dtype=torch.float32); W = torch.tensor(K / K.sum(1, keepdims=True), dtype=torch.float32)
        nf = s.one.shape[1] + fix.shape[1]; s.pi = Net(nf, (3 if arm == 'C' else 2) * L, W); s.vf = Net(nf, 1, W)
        if arm == 'B':                                       # first guess: a reattempt leaves less future cost than waiting
            with torch.no_grad(): s.pi.out.bias[L:] = -float(os.environ.get('RL_BIAS', 2.))
        s.R = int((tb.start[1:] - tb.start[:-1]).max()); n = len(tb.states)
        rows = tb.start[:-1, None] + np.arange(s.R); s.valid = torch.tensor(rows < tb.start[1:, None]); s.rows = np.minimum(rows, len(tb.k) - 1)
        s.cost = torch.tensor(tb.cost, dtype=torch.float32); s.scale = float(tb.B) / 4
        if arm == 'A': s.base = torch.tensor(tb.cost[:, None] + tb.future(V, p.rho), dtype=torch.float32)
        if arm == 'B':                                       # immediate stop and exit costs only
            c0 = np.array([sum(tb.ex[g, c] if x == 2 else tb.cR * x for g, (c, x) in enumerate(zip(tb.states[i], a)) if c) for i, (lo, hi) in enumerate(zip(tb.start[:-1], tb.start[1:])) for a in tb.acts[lo:hi]])
            s.base = torch.tensor(np.repeat(c0[:, None], Z, 1), dtype=torch.float32)
        s.par_slot = torch.tensor(tb.states > 0); s.can = torch.tensor(np.stack([tb.can[g, tb.states[:, g]] for g in range(L)], 1))
        s.acts = torch.tensor(tb.acts); s.logstd = nn.Parameter(torch.full((2 * L,), float(os.environ.get('RL_STD', -1.5 if arm == 'A' else -1.)))) if arm != 'C' else None
        s.act_id = {(i, *a): k for i, (lo, hi) in enumerate(zip(tb.start[:-1], tb.start[1:])) for k, a in ((k, tuple(tb.acts[k])) for k in range(lo, hi))}
        s.code = np.full((n, 3 ** L), -1)
        for (i, *a), k in s.act_id.items(): s.code[i, sum(x * 3 ** g for g, x in enumerate(a))] = k
    def feat(s, S): return torch.cat([s.one[S], s.fix.expand(*S.shape, -1)], -1)
    def mask(s, S): return torch.stack([torch.ones_like(s.par_slot[S]), s.can[S], s.par_slot[S]], -1)
    def values(s, S, x):
        """Latent numbers (waiting, reattempting per slot) -> value of every action row."""
        rows = torch.as_tensor(s.rows)[S]; z = torch.arange(s.p.Z)[None, :, None]; q = s.base[rows, z]; a = s.acts[rows]
        x = x.view(*S.shape, 2, s.L); w = s.scale * x if s.arm == 'A' else s.tb.B * torch.sigmoid(x)
        there = s.par_slot[S][:, :, None]
        return (q + (((a == 0) & there) * w[..., None, 0, :]).sum(-1) + ((a == 1) * w[..., None, 1, :]).sum(-1)).numpy().astype(np.float64)
    @torch.no_grad()
    def act(s, S, noisy=True):
        """Returns action rows, cost by zone, what was sampled and its log chance per zone."""
        St = torch.as_tensor(S); o = s.pi(s.feat(St)); tb = s.tb
        if s.arm == 'C':
            lg = o.view(*S.shape, s.L, 3).masked_fill(~s.mask(St), -1e9); d = torch.distributions.Categorical(logits=lg)
            x = d.sample() if noisy else lg.argmax(-1); lp = d.log_prob(x).sum(-1); X = x.numpy().copy()
            T = act_dir(s.p.D, s.p.master, s.p.C, X, (lg[..., 1] - lg[..., 0]).numpy(), tb.can)
            A = s.code[S, (X * 3 ** np.arange(s.L)).sum(-1)]
        else:
            d = torch.distributions.Normal(o, s.logstd.exp()); x = d.sample() if noisy else o; lp = s.logp(St, d, x)
            A, T = act_opt(s.p.D, s.p.master, s.p.C, s.values(St, x), S, tb.start, tb.k, s.L)
        return A, T + tb.cost[A], x, lp
    def logp(s, St, d, x):
        there = s.par_slot[St]; return (d.log_prob(x) * torch.cat([there, s.can[St]], -1)).sum(-1)
    def evaluate(s, U, warm=10):
        e = Env(s.p, len(U), 0); tot = np.zeros(len(U))
        for d in range(U.shape[1]):
            A, c, *_ = s.act(e.S, False); tot += c.sum(1) * (d >= warm); e.step(A, U[:, d])
        return tot / (U.shape[1] - warm)

def train(p, arm, seed, updates, V, E=None, T=32, gam=.95, lam=.9, log=None):
    E = E or 1280 // max(p.Z, 20)                               # about the same number of zone days per update for every size
    ag = Agent(p, arm, seed, V); env = Env(p, E, seed); par = list(ag.pi.parameters()) + ([] if ag.logstd is None else [ag.logstd])
    lr = float(os.environ.get('RL_LR', 1e-3))
    op, ov = torch.optim.Adam(par, lr), torch.optim.Adam(ag.vf.parameters(), 1e-3); Uv = p.noise(64, 60, 4); hist = []; best = (np.inf, None)
    norm = None
    for it in range(updates + 1):
        if it % 10 == 0:                                    # keep the best network on separate validation paths
            c = ag.evaluate(Uv).mean(); hist.append((it, float(c)))
            if c < best[0]: best = (c, {k: v.clone() for k, v in ag.pi.state_dict().items()}, it)
            if log: print(it, c, flush=True)
        if it == updates: break
        for o in (op, ov):
            for g in o.param_groups: g['lr'] = (lr if o is op else 1e-3) * (1 - .9 * it / updates)
        S, X, LP, R = [], [], [], []
        for _ in range(T):
            A, c, x, lp = ag.act(env.S); S.append(env.S); X.append(x); LP.append(lp); R.append(c); env.step(A)
        S.append(env.S); R = torch.tensor(np.array(R), dtype=torch.float32)
        if norm is None: mu, norm = R.mean(), R.std() * 3
        S = torch.as_tensor(np.array(S)); f = ag.feat(S.view(-1, p.Z)); rew = (R - mu) / norm
        with torch.no_grad(): v = ag.vf(f)[..., 0].view(T + 1, E, p.Z)
        adv = torch.zeros(T, E, p.Z); last = 0
        for t in reversed(range(T)): last = rew[t] + gam * v[t + 1] - v[t] + gam * lam * last; adv[t] = last
        ret = (adv + v[:-1]).view(-1, p.Z); a = -torch.einsum('yz,tez->tey', ag.near, adv).reshape(-1, p.Z); a = (a - a.mean()) / (a.std() + 1e-8)
        S, X, LP, f = S[:-1].view(-1, p.Z), torch.cat(X), torch.cat(LP), f[:E * T]
        for ep in range(4):
            stop = False
            for b in torch.randperm(E * T).split(E * T // 8):
                o = ag.pi(f[b])
                if arm == 'C':
                    d = torch.distributions.Categorical(logits=o.view(*S[b].shape, ag.L, 3).masked_fill(~ag.mask(S[b]), -1e9)); lp = d.log_prob(X[b]).sum(-1); ent = d.entropy().sum(-1).mean()
                else: d = torch.distributions.Normal(o, ag.logstd.exp()); lp = ag.logp(S[b], d, X[b]); ent = ag.logstd.mean()
                ra = (lp - LP[b]).exp(); loss = -torch.min(ra * a[b], ra.clamp(.8, 1.2) * a[b]).mean() - .003 * ent * (1 - it / updates)
                op.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(par, .5); op.step()
                lv = ((ag.vf(f[b])[..., 0] - ret[b]) ** 2).mean(); ov.zero_grad(); lv.backward(); nn.utils.clip_grad_norm_(ag.vf.parameters(), 1.); ov.step()
                if ((ra - 1) - (lp - LP[b])).mean().item() > .03: stop = True; break
            if stop: break
    ag.pi.load_state_dict(best[1]); return ag, hist, best[2]

if __name__ == '__main__':
    torch.set_num_threads(1); torch.set_flush_denormal(True); out, Z, i, arm, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]); up = int(sys.argv[6]) if len(sys.argv) > 6 else 100
    t0 = time.time(); extra = {}
    if Z == 3:
        import route_exact as x, route_random as rr
        d = rr.draw(i); d.pop('N', 0); d.pop('L', 0); p = r.Problem(**d, L=3); extra['optimum'] = float(x.make(**d).optimal()[0])
    else: p = r.Problem(**r.draw(i, Z)[0])
    bd = r.bound(p); sets, b = tune(p, (np.array(bd['fee']), bd['price'])); aware = [n for n in sets if n not in ('blind', 'myopic')]
    top = min(b, key=lambda n: b[n][0]); start = min(aware, key=lambda n: b[n][0]); V = sets[start][b[start][1]][1]
    ag, hist, used = train(p, arm, seed, up, V, log=len(sys.argv) > 7)
    U = p.noise(256, 110, 2) if Z > 3 else p.noise(512, 410, 2); c = ag.evaluate(U); s = sets[top][b[top][1]]; c0 = p.run(s[1], U, real=s[2], per=s[3])[0]
    myo = p.run(sets['myopic'][0][1], U)[0]; n = len(c)
    res = dict(Z=Z, i=i, arm=arm, seed=seed, rule=top, start=start, updates=up, used=used, cost=c.mean(), rule_cost=c0.mean(), myopic_cost=myo.mean(), bound=bd['bound'],
               gap_pct=100 * (c.mean() / c0.mean() - 1), se_pct=100 * (c - c0).std(ddof=1) / n ** .5 / c0.mean(), paths=[round(float(v), 4) for v in c - c0], hist=hist, sec=time.time() - t0, **extra)
    os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(res, open(out, 'w'), default=float)
    print({k: v for k, v in res.items() if k not in ('paths', 'hist')}, flush=True)
