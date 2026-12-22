"""Search for the three-zone problem on which the best route-aware rule does worst (same parameter ranges as
route_random.py). Usage: python -X utf8 analysis/route_stress.py results/route CHAIN SECONDS"""
import glob, json, sys, time
import numpy as np
from route_exact import make, rules
from route_random import draw

AWARE = ('price, true tour today', 'zone prices from the bound', 'zone prices, tuned')
LOW = dict(scale=.1, h=.1, cD=1., B=4.)
HIGH = dict(scale=1.5, h=1.2, cD=4., B=15.)
CH = [(0, .4), (0, .15), (.2, .95), (.1, .85), (.05, .5), (.2, .95), (0, .8), (.1, .5), (.2, .95), (.6, 1)]

def move(k, g, size=.2):
    k = json.loads(json.dumps(k))
    clip = lambda x, lo, hi: float(np.clip(x + g.normal(0, size * (hi - lo)), lo, hi))
    for a in LOW:
        k[a] = clip(k[a], LOW[a], HIGH[a])
    k['rho'] = [clip(x, .3, 1.) for x in k['rho']]
    k['C'] = int(np.clip(k['C'] + g.integers(-1, 2), 1, 5))
    k['ch'] = [clip(x, *b) for x, b in zip(k['ch'], CH)]
    k['ch'][3] = min(k['ch'][3], .9 - k['ch'][4]); k['ch'][6] = min(k['ch'][6], .9 - k['ch'][7])
    xy = []
    for x, y in k['xy']:
        r, t = clip(np.hypot(x, y), .4, 1.6), np.arctan2(y, x) + g.normal(0, .8)
        xy.append((float(r * np.cos(t)), float(r * np.sin(t))))
    k['xy'] = xy
    return k

if __name__ == '__main__':
    path, c, t0 = sys.argv[1], int(sys.argv[2]), time.time()
    known = sum((json.load(open(f)) for f in glob.glob(path + '/random_*.json')), [])
    score = lambda x: min(x['gap'][a] for a in AWARE)
    known.sort(key=score, reverse=True)
    k, best = draw(known[c]['seed']), score(known[c])
    g, log = np.random.default_rng([11, c]), [dict(gap=best, start=known[c]['seed'])]
    while time.time() - t0 < float(sys.argv[3]):
        new = move(k, g)
        x = rules(make(**new)); s = score(x)
        log.append(dict(gap=s, problem=new, **{'all gaps': x['gap']}, bound_below=x['bound_below']))
        if s > best: k, best = new, s
        json.dump(log, open(f'{path}/stress_{c}.json', 'w'), indent=1)
    print(c, len(log) - 1, best)
