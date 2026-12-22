"""Table of the simulation step and of learning on the 12 problems: % change against the best simple rule on the test paths."""
import json, glob, numpy as np
R = 'results/route_large/'
def load(f): return json.load(open(f, encoding='utf8'))
def learned(arm, Z, i):
    """Mean over seeds, two-standard-error half width of the paired difference of that mean, and each seed."""
    fs = sorted(glob.glob(f'{R}rl/{arm}_z{Z}_{i}_s*.json'))
    if not fs: return None
    d = [load(f) for f in fs]; P = np.array([x['paths'] for x in d]); c0 = d[0]['rule_cost']; m = P.mean(0)
    return dict(mean=100 * m.mean() / c0, se=100 * m.std(ddof=1) / len(m) ** .5 / c0, seeds=[100 * p.mean() / c0 for p in P],
                bound=d[0]['bound'], rule=d[0]['rule'], rule_cost=c0, seed_se=[x['se_pct'] for x in d], used=[x['used'] for x in d], sec=[x['sec'] for x in d])
def table():
    out = []
    for Z in (20, 40, 60):
        for i in range(4):
            row = dict(Z=Z, i=i)
            try: s = load(f'{R}rollout/z{Z}_{i}.json'); row['S'] = s
            except FileNotFoundError: pass
            for a in 'ABC':
                v = learned(a, Z, i)
                if v: row[a] = v
            out.append(row)
    return out
if __name__ == '__main__':
    for r in table():
        t = f"{r['Z']} {r['i']}"
        for a in 'ABC':
            if a in r:
                v = r[a]; t += f" | {a} {v['mean']:+.2f} ({v['se']:.2f}) [{' '.join(f'{x:+.2f}' for x in v['seeds'])}] {v['used']}"
        if 'S' in r: t += ' | S ' + str({k: (round(v, 2) if isinstance(v, float) else v) for k, v in (r['S'] if isinstance(r['S'], dict) else r['S'][0]).items() if k in ('base', 'change_pct', 'se_pct', 'days_changed')})
        if 'A' in r: t += f" | rule {r['A']['rule']} above bound {100 * (r['A']['rule_cost'] / r['A']['bound'] - 1):.1f}"
        print(t)
