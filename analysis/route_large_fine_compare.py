"""Learned policies against the finely tuned rule, paired on the test paths. Run after route_large_fine.py. Usage: ... [Z i]
With Z i: store the test costs of the coarse rule, path by path. Without: print and save results/route_large/fine_compare.json."""
import sys, json, glob, os
import numpy as np
R = 'results/route_large/'; load = lambda f: json.load(open(f, encoding='utf8'))
if len(sys.argv) > 1:
    import route_large as r, route_large_run as rr
    Z, i = int(sys.argv[1]), int(sys.argv[2]); p = r.Problem(**r.draw(i, Z)[0]); old = load(f'{R}rules/z{Z}_{i}.json'); bd = old['bound']
    sets, best = rr.tune(p, (np.array(bd['fee']), bd['price'])); n = old['best']; s = sets[n][best[n][1]]
    c = p.run(s[1], p.noise(256, 110, 2), real=s[2], per=s[3])[0]; os.makedirs(R + 'coarse', exist_ok=True)
    assert abs(c.mean() - load(f'{R}fine/z{Z}_{i}.json')['coarse_cost']) < 1e-9
    json.dump(c.tolist(), open(f'{R}coarse/z{Z}_{i}.json', 'w')); sys.exit()
out = {}
for Z in (20, 40, 60):
    for i in range(4):
        k = f'z{Z}_{i}'
        if not os.path.exists(f'{R}fine/{k}.json') or not os.path.exists(f'{R}coarse/{k}.json'): print('missing', k); continue
        f = load(f'{R}fine/{k}.json'); c0 = np.array(load(f'{R}coarse/{k}.json')); d = np.array(f['paths']) - c0
        o = {'fine': [100 * d.mean() / c0.mean(), 100 * d.std(ddof=1) / 16 / c0.mean()]}
        for a in 'ABC':
            q = [np.array(load(g)['paths']) for g in sorted(glob.glob(f'{R}rl/{a}_{k}_s*.json'))]; assert len(q) == 3
            m = np.mean(q, 0); e = m - d; pc = np.array(f['paths']).mean()
            o[a] = [100 * m.mean() / c0.mean(), 100 * m.std(ddof=1) / 16 / c0.mean()]; o[a + '_fine'] = [100 * e.mean() / pc, 100 * e.std(ddof=1) / 16 / pc]
        out[k] = o; print(k, {a: f'{v[0]:+.2f} ({v[1]:.2f})' for a, v in o.items()})
json.dump(out, open(R + 'fine_compare.json', 'w'))
