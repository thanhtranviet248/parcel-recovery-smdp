"""H1: does time already spent in a delivery stage help predict completion,
beyond hour, weekday and observed parcel characteristics?

Usage: python analysis/h1_elapsed_time.py data/raw/jd_msom2020 results/h1
Input is the JD.com MSOM 2020 data (delivery and order files).

Part A  Hourly completion probability, tested on three later weeks (rolling origin).
        const   constant probability (memoryless)
        clock   hour + weekday (time-inhomogeneous Markov)
        clock+e clock + elapsed hours (semi-Markov)
        full    clock + destination, origin, seller type, promise, backlog
        full+e  full + elapsed hours
Part B  Same tests on simulated durations that follow `full` by construction.
        Elapsed time should then add nothing (negative control).
Part C  Parcels compared within the same place and calendar day:
        chance of completion that day by number of days already waited.
"""
import json, sys
import numpy as np, pandas as pd, lightgbm as lgb

SRC, OUT = sys.argv[1], sys.argv[2]
SEED, MAXH, B = 20261221, 240, 2000
T0 = pd.Timestamp('2018-03-01')
FOLDS = [('2018-03-15', '2018-03-22'), ('2018-03-22', '2018-03-29'), ('2018-03-29', '2018-04-05')]
STAGES = {'ship_to_station': ('ship_out_time', 'arr_station_time'),
          'station_to_customer': ('arr_station_time', 'arr_time')}
OBS = ['des', 'ori', 'type', 'promise', 'backlog']
MODELS = {'clock': ['hod', 'dow'], 'clock+e': ['hod', 'dow', 'e'],
          'full': ['hod', 'dow'] + OBS, 'full+e': ['hod', 'dow'] + OBS + ['e']}
CAT = ['dow', 'des', 'ori', 'type', 'promise']
P = dict(objective='binary', learning_rate=0.1, num_leaves=63, min_data_in_leaf=200,
         max_bin=255, seed=SEED, deterministic=True, force_col_wise=True, verbose=-1)
rng = np.random.default_rng(SEED)
hrs = lambda s: ((s - T0).dt.total_seconds() // 3600).astype(int)


def load():
    d = pd.read_csv(f'{SRC}/JD_delivery_data.csv',
                    parse_dates=['ship_out_time', 'arr_station_time', 'arr_time'])
    o = pd.read_csv(f'{SRC}/JD_order_data.csv', usecols=['order_ID', 'promise', 'dc_ori', 'dc_des'])
    o = o.drop_duplicates('order_ID')
    d = d.merge(o, on='order_ID', how='left', validate='m:1')
    d['promise'] = pd.to_numeric(d.promise, errors='coerce').fillna(0).astype(int)
    return d.rename(columns={'dc_ori': 'ori', 'dc_des': 'des'})


def spells(d, stage):
    a, b = STAGES[stage]
    s = pd.DataFrame({'start': hrs(d[a]), 'end': hrs(d[b])}).join(d[['des', 'ori', 'type', 'promise']])
    bad = int((s.end < s.start).sum())
    return s[s.end >= s.start].reset_index(drop=True), bad


def backlog_table(s):
    """Parcels present per destination at the start of each hour, relative to that destination's mean."""
    n = max(s.end.max(), s.start.max()) + MAXH + 2
    w = np.zeros((s.des.max() + 1, n))
    np.add.at(w, (s.des, s.start), 1)
    np.add.at(w, (s.des, s.end + 1), -1)
    w = w.cumsum(1)
    past = w.cumsum(1) / np.arange(1, n + 1)  # running mean: no future information
    return np.log((w + 1) / (past + 1))


def expand(s, back):
    """One row per parcel and hour at risk; durations are cut at MAXH."""
    dur = (s.end - s.start).to_numpy()
    n = np.minimum(dur, MAXH) + 1
    i = np.repeat(np.arange(len(s)), n)
    e = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    t = s.start.to_numpy()[i] + e
    x = pd.DataFrame({'e': e, 't': t, 'hod': t % 24, 'dow': (t // 24 + 3) % 7})
    for c in ['des', 'ori', 'type', 'promise']:
        x[c] = s[c].to_numpy()[i]
    x['backlog'] = back[x.des, x.t]
    x['y'] = (e == dur[i]).astype('int8')
    return x


def fit(x, f):
    return lgb.train(P, lgb.Dataset(x[f], x.y, categorical_feature=[c for c in f if c in CAT]), 200)


def nll(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -np.where(y == 1, np.log(p), np.log1p(-p))


def evaluate(x):
    out = []
    for lo, hi in FOLDS:
        lo, hi = [(pd.Timestamp(v) - T0).days * 24 for v in (lo, hi)]
        tr, te = x[x.t < lo], x[(x.t >= lo) & (x.t < hi)]
        r = te[['t', 'e', 'y']].copy()
        r['const'] = nll(te.y.to_numpy(), np.full(len(te), tr.y.mean()))
        for m, f in MODELS.items():
            r[m] = nll(te.y.to_numpy(), fit(tr, f).predict(te[f]))
        out.append(r)
    return pd.concat(out)


def gains(r):
    """Percent reduction in log-loss; intervals resample whole calendar days."""
    rows = []
    groups = {'all': r.e >= 0, '0-5 h': r.e < 6, '6-23 h': (r.e >= 6) & (r.e < 24), '24+ h': r.e >= 24}
    for g, k in groups.items():
        q = r[k]
        day = q.groupby(q.t // 24)[['const', *MODELS]].sum().to_numpy()
        w = rng.multinomial(len(day), np.full(len(day), 1 / len(day)), B)
        bs, pt = w @ day, day.sum(0)
        col = ['const', *MODELS]
        for a, b in [('const', 'clock'), ('clock', 'clock+e'), ('clock', 'full'), ('full', 'full+e')]:
            i, j = col.index(a), col.index(b)
            v = 100 * (1 - bs[:, j] / bs[:, i])
            rows.append(dict(elapsed=g, base=a, model=b, rows=int(len(q)), events=int(q.y.sum()), days=len(day),
                             base_logloss=pt[i] / len(q), gain_pct=100 * (1 - pt[j] / pt[i]),
                             lo=np.quantile(v, .025), hi=np.quantile(v, .975)))
    return pd.DataFrame(rows)


def simulate(s, x, back):
    """Durations with no memory, given `full` fitted to the real data."""
    f = MODELS['full']
    m, z = fit(x, f), s.copy()
    alive, end = np.arange(len(s)), (s.start + MAXH + 1).to_numpy()
    for e in range(MAXH + 1):
        c = s.iloc[alive]
        t = c.start.to_numpy() + e
        q = pd.DataFrame({'hod': t % 24, 'dow': (t // 24 + 3) % 7, 'des': c.des.to_numpy(), 'ori': c.ori.to_numpy(),
                          'type': c.type.to_numpy(), 'promise': c.promise.to_numpy(),
                          'backlog': back[c.des.to_numpy(), t]})
        hit = rng.random(len(q)) < m.predict(q[f])
        end[alive[hit]] = t[hit]
        alive = alive[~hit]
        if not len(alive):
            break
    z['end'] = end
    return z


def same_day(s, strata, snap=8, top=4):
    """Mantel-Haenszel risk ratio of completing today, by midnights already waited, against one midnight.
    Parcels present at `snap`:00 are compared only within the same strata and date."""
    rows = []
    for D in range(1, 35):
        t = D * 24 + snap
        k = s[(s.start < t) & (s.end >= t)]
        rows.append(k.assign(date=D, age=np.minimum(D - k.start // 24, top), y=(k.end < (D + 1) * 24).astype(int)))
    r = pd.concat(rows)
    c = r.groupby([*strata, 'date', 'age']).y.agg(['sum', 'size']).unstack(fill_value=0)
    dates, res = c.index.get_level_values('date'), []
    for a in range(top + 1):
        raw = r[r.age == a].y
        row = dict(days_waited=f'{a}+' if a == top else str(a), n=len(raw), raw_prob=raw.mean())
        if a == 1:
            row.update(n_compared=len(raw), rr=1.0, lo=1.0, hi=1.0)
        else:
            y1, n1, y0, n0 = c['sum'][a], c['size'][a], c['sum'][1], c['size'][1]
            N = (n1 + n0).replace(0, np.nan)
            num, den = (y1 * n0 / N).groupby(dates).sum(), (y0 * n1 / N).groupby(dates).sum()
            w = rng.multinomial(len(num), np.full(len(num), 1 / len(num)), B)
            v = (w @ num.to_numpy()) / (w @ den.to_numpy())
            row.update(n_compared=int(n1[n0 > 0].sum()), rr=num.sum() / den.sum(),
                       lo=np.quantile(v, .025), hi=np.quantile(v, .975))
        res.append(row)
    return pd.DataFrame(res)


def main():
    d, meta, A, C = load(), {}, [], []
    for stage in STAGES:
        s, bad = spells(d, stage)
        back = backlog_table(s)
        x = expand(s, back)
        meta[stage] = dict(parcels=len(s), dropped_negative=bad, cut_at_maxh=int((s.end - s.start > MAXH).sum()),
                           rows=len(x))
        A.append(gains(evaluate(x)).assign(stage=stage, data='real'))
        z = simulate(s, x, back)
        A.append(gains(evaluate(expand(z, back))).assign(stage=stage, data='simulated, no memory'))
        lane = ['des', 'ori']
        for name, st in {'place': lane, 'place, type, promise': lane + ['type', 'promise']}.items():
            for lab, u in {'real': s, 'simulated, no memory': z}.items():
                C.append(same_day(u, st).assign(stage=stage, strata=name, data=lab))
        print(stage, meta[stage], flush=True)
    pd.concat(A).to_csv(f'{OUT}/prediction_gains.csv', index=False, float_format='%.5g')
    pd.concat(C).to_csv(f'{OUT}/same_day_comparison.csv', index=False, float_format='%.5g')
    json.dump(meta, open(f'{OUT}/data_summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
