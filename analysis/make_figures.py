"""Draws the result figures of the paper from the files in results/.
Run from the project root: python analysis/make_figures.py [output folder, default figures/]"""
import csv, glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
INK, MUTED, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 9,
                     'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': AXIS, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 9, 'axes.titlelocation': 'left', 'pdf.fonttype': 42})


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def same_day():
    rows = [r for r in csv.DictReader(open(ROOT / 'results/h1/same_day_comparison.csv', encoding='utf8'))
            if r['strata'] == 'place, type, promise' and r['data'] == 'real']
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7))
    for ax, stage, title, ticks in [
            (axs[0], 'ship_to_station', '(a) Shipping to station', [.5, 1, 2, 5, 10]),
            (axs[1], 'station_to_customer', '(b) Station to customer', [.6, .8, 1, 1.2])]:
        d = [r for r in rows if r['stage'] == stage]
        x = np.arange(len(d))
        rr, lo, hi = (np.array([float(r[k]) for r in d]) for k in ('rr', 'lo', 'hi'))
        ax.axhline(1, color=AXIS, lw=1, zorder=1)
        ax.plot(x, rr, color=BLUE, lw=2, zorder=2)
        ax.errorbar(x, rr, [rr - lo, hi - rr], fmt='o', ms=6, color=BLUE, elinewidth=1.4, capsize=3, zorder=3)
        ax.set_yscale('log')
        ax.set_yticks(ticks, [f'{t:g}' for t in ticks]); ax.minorticks_off()
        ax.set_xticks(x, [r['days_waited'] if i < len(d) - 1 else r['days_waited'].rstrip('+') + '+' for i, r in enumerate(d)])
        ax.grid(axis='y', color=GRID, lw=.6); ax.set_axisbelow(True)
        ax.set_title(title); ax.set_xlabel('Midnights already spent in the stage')
    axs[0].set_ylabel('Relative probability of leaving\nthe stage that day (log scale)')
    fig.tight_layout(w_pad=2.5); save(fig, 'same_day')


def scarcity():
    d = json.load(open(ROOT / 'results/fleet/random.json', encoding='utf8'))
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.8))
    for ax, stat, title in [(axs[0], 'median', '(a) Median'), (axs[1], 'p90', '(b) 90th percentile')]:
        for w, c, m, lab in [('duration', BLUE, 'o', 'Waiting lowers the probabilities'), ('types', ORANGE, 's', 'Hidden parcel types')]:
            v = d['summary'][w]['relative'][stat]
            x = [float(k) for k in v if float(k) <= 2]
            ax.plot(x, [v[k] for k in v if float(k) <= 2], color=c, marker=m, ms=5, lw=2, label=lab)
        ax.set_ylim(0); ax.grid(axis='y', color=GRID, lw=.6); ax.set_axisbelow(True)
        ax.set_title(title); ax.set_xlabel('Capacity ratio (scarcer to the left)')
    axs[0].set_ylabel('Extra cost from ignoring\nelapsed time (%)')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(.5, 1.06))
    fig.tight_layout(w_pad=2.5); save(fig, 'scarcity')


def regions():
    from fleet import duration_world, solve, types_world
    from fleet_experiments import TYPES
    lams = np.linspace(0, 2, 161)
    cols = [GRID, BLUE, ORANGE, AQUA]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.8), sharey=True)
    for ax, w, title in [(axs[0], duration_world(), '(a) Waiting lowers the probabilities'), (axs[1], types_world(**TYPES), '(b) Hidden parcel types')]:
        M = solve(w, lams)[:, 0, :11].argmin(-1)
        R = M == 1
        assert not (R[1:] & ~R[:-1]).any(), 'reattempt region is not ordered in the price'
        ax.pcolormesh(np.arange(12) - .5, np.r_[lams - .00625, 2.00625], M, cmap=ListedColormap(cols), vmin=-.5, vmax=3.5, rasterized=True)
        ax.set_xticks(range(0, 11, 2)); ax.set_xlabel('Days since last event, $a$'); ax.set_title(title)
        print(title, 'actions shown', sorted(set(M.ravel())), 'lambda=0 row', M[0], 'highest price with reattempt by age', [round(float(lams[R[:, a]].max()), 3) if R[:, a].any() else None for a in range(11)])
    axs[0].set_ylabel('Price of one reattempt, $\\lambda$')
    fig.legend([Patch(color=c) for c in cols[:3]], ['Wait', 'Reattempt', 'Redirect'], loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(.5, 1.06))
    fig.tight_layout(w_pad=2); save(fig, 'regions')


def routes():
    d = [x for f in sorted(glob.glob(str(ROOT / 'results/route/random_*.json'))) for x in json.load(open(f, encoding='utf8')) if x['states_with_reattempts'] > .05]
    names = [('myopic', 'Myopic'), ('price, blind to routes', 'Price, ignoring routes'), ('zone prices from the bound', 'Zone prices from the bound'),
             ('zone prices, tuned', 'Zone prices, tuned'), ('price, true tour today', "Price with today's true tour"), ('price, true tour today + one improvement', 'True-tour price + one improvement step')]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    for i, (k, lab) in enumerate(names):
        v = np.maximum([x['gap'][k] for x in d], 0)
        ax.scatter(v, i + rng.uniform(-.22, .22, len(v)), s=16, color=BLUE, alpha=.45, lw=0)
        ax.plot([np.median(v)] * 2, [i - .34, i + .34], color=INK, lw=2)
        print(lab, np.round([np.median(v), np.percentile(v, 90), max(v)], 2))
    ax.set_xscale('symlog', linthresh=1); ax.set_xticks([0, .5, 1, 2, 5, 10, 20, 50, 100, 200], ['0', '0.5', '1', '2', '5', '10', '20', '50', '100', '200']); ax.minorticks_off()
    ax.set_xlim(-.05, 300); ax.set_yticks(range(len(names)), [n[1] for n in names]); ax.invert_yaxis()
    ax.tick_params(axis='y', length=0, labelcolor=INK); ax.grid(axis='x', color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.set_xlabel('Cost above the exact optimum (%; linear below 1, log above)')
    fig.tight_layout(); save(fig, 'routes'); print(len(d), 'problems')


def strips(ax, rows, rng):
    for i, (lab, v) in enumerate(rows):
        ax.scatter(v, i + rng.uniform(-.22, .22, len(v)), s=16, color=BLUE, alpha=.45, lw=0)
        ax.plot([np.median(v)] * 2, [i - .34, i + .34], color=INK, lw=2)
        print(lab, np.round([np.median(v), np.percentile(v, 90), max(v)], 2))
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.tick_params(axis='y', length=0, labelcolor=INK); ax.grid(axis='x', color=GRID, lw=.6); ax.set_axisbelow(True)


def large():
    d = [json.load(open(f, encoding='utf8')) for f in sorted(glob.glob(str(ROOT / 'results/route_large/rules/*.json')))]
    names = [('myopic', 'Myopic'), ('blind', 'Price, ignoring routes'), ('true tour', "Price with today's true tour"),
             ('zone bound', 'Zone prices from the bound'), ('zone tuned', 'Zone prices, tuned')]
    g = lambda x, k: max(100 * (x['rules'][k]['cost'] / x['bound']['bound'] - 1), 0)
    rows = [(lab, [g(x, k) for x in d]) for k, lab in names]
    rows.append(('Best of these rules', [min(g(x, k) for k, _ in names) for x in d]))
    fig, ax = plt.subplots(figsize=(6.8, 2.9)); strips(ax, rows, np.random.default_rng(0))
    ax.set_xscale('symlog', linthresh=1); ax.set_xticks([0, .5, 1, 2, 5, 10, 20, 50, 100, 200], ['0', '0.5', '1', '2', '5', '10', '20', '50', '100', '200']); ax.minorticks_off()
    ax.set_xlim(-.05, 400); ax.set_xlabel('Cost above the lower bound (%; linear below 1, log above)')
    fig.tight_layout(); save(fig, 'large'); print(len(d), 'large problems')


same_day(); scarcity(); routes(); regions(); large()
