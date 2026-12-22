"""Runs the learning and simulation-step experiments of docs/large_route_design.md, a few processes at a time, at low priority.

Usage: python analysis/route_queue.py ARMS [processes]     (ARMS: any of A, B, C, S, T; S = simulation step, T = all arms on three-zone problems 38, 27, 7). Finished files are skipped.
"""
import sys, os, subprocess, time, psutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
arms, most = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8; UPDATES = 120
os.makedirs('results/route_large/rl', exist_ok=True); os.makedirs('results/route_large/rollout', exist_ok=True); os.makedirs('results/route_large/rl3', exist_ok=True)
jobs = []
for arm in arms:
    if arm == 'S': jobs += [(f'results/route_large/rollout/z{Z}_{i}.json', ['analysis/route_large_run.py', 'results/route_large/rollout', Z, i, i + 1, 'rollout']) for Z in (60, 40, 20) for i in range(4)]
    elif arm == 'T': jobs += [(o, ['analysis/route_rl.py', o, 3, i, b, s, UPDATES]) for i in (38, 27, 7) for b in 'ABC' for s in range(3) for o in [f'results/route_large/rl3/{b}_{i}_s{s}.json']]
    else: jobs += [(o, ['analysis/route_rl.py', o, Z, i, arm, s, UPDATES]) for s in range(3) for Z in (60, 40, 20) for i in range(4) for o in [f'results/route_large/rl/{arm}_z{Z}_{i}_s{s}.json']]
env = dict(os.environ, PYTHONPATH='analysis', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
def lines():
    out = []
    for q in psutil.process_iter(['name', 'cmdline']):
        c = ' '.join(q.info['cmdline'] or [])
        if 'python' in (q.info['name'] or '').lower() and ('route_rl.py' in c or 'route_large_run.py' in c): out.append(c)
    return out
for out, cmd in jobs:
    while True:
        run = lines()
        if len(run) < most: break
        time.sleep(3)
    a = ' '.join(map(str, cmd))
    if os.path.exists(out) or any(a in c for c in run): continue
    subprocess.Popen([sys.executable, '-X', 'utf8', *map(str, cmd)], env=env, creationflags=getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0),
                     stdout=subprocess.DEVNULL, stderr=open(out.replace('.json', '.err'), 'w')); time.sleep(1)
while any(any(' '.join(map(str, c)) in l for _, c in jobs) for l in lines()): time.sleep(3)
print('missing', [o for o, _ in jobs if not os.path.exists(o)])
