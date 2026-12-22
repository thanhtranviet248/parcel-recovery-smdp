"""Simple rules, bound (all problems) and rollout (first four of each size). Usage: OUT_DIR Z first last [rollout]"""
import sys, os, json, time
import numpy as np
import route_large as r

def tune(p, dual):
    U = p.noise(128, 70, 1); sets = p.settings(dual); best = {}
    for name, l in sets.items():
        c = [p.run(V, U, real=re, per=pe)[0].mean() for _, V, re, pe in l]; best[name] = (min(c), int(np.argmin(c)))
    return sets, best

if __name__ == '__main__':
    out, Z, a, b = sys.argv[1], *map(int, sys.argv[2:5]); os.makedirs(out, exist_ok=True)
    for i in range(a, b):
        t = time.time(); k, kappa = r.draw(i, Z); p = r.Problem(**k)
        bd = r.bound(p); sets, best = tune(p, (np.array(bd['fee']), bd['price'])); f = f'{out}/z{Z}_{i}.json'
        if len(sys.argv) > 5:
            lab = [(n, j) for n in sets for j in range(len(sets[n])) if n != 'myopic']; al = [sets[n][j] for n, j in lab]
            top = min((v, n) for n, v in best.items())[1]; base = lab.index((top, best[top][1]))
            U = p.noise(64, 60, 3); c, ch = r.rollout(p, al, base, U, i); c0 = p.run(al[base][1], U, real=al[base][2], per=al[base][3])[0]
            res = dict(Z=Z, i=i, base=top, cost=c.mean(), base_cost=c0.mean(), change_pct=100 * (c.mean() / c0.mean() - 1), se_pct=100 * (c - c0).std(ddof=1) / 8 / c0.mean(), days_changed=ch, sec=time.time() - t)
            json.dump(res, open(f, 'w'), indent=1); print(res, flush=True); continue
        U = p.noise(256, 110, 2); res = dict(Z=Z, i=i, clustered=i % 2, kappa=kappa, C=p.C, par=p.par, bound=bd, rules={})
        for n, l in sets.items():
            c, tl, ns, _ = p.run(l[best[n][1]][1], U, real=l[best[n][1]][2], per=l[best[n][1]][3])
            res['rules'][n] = dict(setting=str(l[best[n][1]][0]), tuned_cost=best[n][0], cost=c.mean(), se=c.std(ddof=1) / 16, tour=tl.mean(), stops=ns.mean())
        res['best'] = min(best, key=lambda n: best[n][0]); res['sec'] = time.time() - t
        json.dump(res, open(f, 'w'), indent=1)
        print(Z, i, res['best'], {n: round(100 * (v['cost'] / bd['bound'] - 1), 2) for n, v in res['rules'].items()}, bd['closed'], round(ns.mean(), 1), round(res['sec']), flush=True)
