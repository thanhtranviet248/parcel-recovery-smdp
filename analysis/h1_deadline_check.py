"""Check added after seeing the H1 results: is elapsed time only a stand-in for urgency?

Adds hours since the order was placed to the `full` model. Together with the promise
already in `full`, this gives the time left to the promised date. Elapsed time in the
stage must still improve predictions on top of that.

Usage (once per stage, can run in parallel):
  python analysis/h1_deadline_check.py data/raw/jd_msom2020 results/h1 ship_to_station
  python analysis/h1_deadline_check.py data/raw/jd_msom2020 results/h1 station_to_customer
"""
import sys
import pandas as pd
import h1_elapsed_time as h

U = h.MODELS['full'] + ['since_order']
h.P['num_threads'] = 8
h.MODELS = {'full': h.MODELS['full'], 'full+u': U, 'full+u+e': U + ['e']}


def gains(r):
    rows = []
    for g, k in {'all': r.e >= 0, '0-5 h': r.e < 6, '6-23 h': (r.e >= 6) & (r.e < 24), '24+ h': r.e >= 24}.items():
        day = r[k].groupby(r[k].t // 24)[list(h.MODELS)].sum().to_numpy()
        w = h.rng.multinomial(len(day), [1 / len(day)] * len(day), h.B)
        bs, pt = w @ day, day.sum(0)
        for a, b, i, j in [('full', 'full+u', 0, 1), ('full+u', 'full+u+e', 1, 2)]:
            v = pd.Series(100 * (1 - bs[:, j] / bs[:, i]))
            rows.append(dict(elapsed=g, base=a, model=b, gain_pct=100 * (1 - pt[j] / pt[i]),
                             lo=v.quantile(.025), hi=v.quantile(.975)))
    return pd.DataFrame(rows)


d = h.load()
o = pd.read_csv(f'{h.SRC}/JD_order_data.csv', usecols=['order_ID', 'order_time'])
o['order_time'] = pd.to_datetime(o.order_time, format='ISO8601')
d = d.merge(o.groupby('order_ID', as_index=False).order_time.min(), on='order_ID', how='left', validate='m:1')
stage = sys.argv[3]
a, b = h.STAGES[stage]
s, _ = h.spells(d, stage)
placed = h.hrs(d.order_time)[h.hrs(d[b]) >= h.hrs(d[a])].to_numpy()
x = h.expand(s, h.backlog_table(s))
x['since_order'] = x.t.to_numpy() - placed.repeat((s.end - s.start).clip(upper=h.MAXH) + 1)
print(stage, 'entered before order hour:', int((placed > s.start).sum()), flush=True)
r = gains(h.evaluate(x)).assign(stage=stage)
r.to_csv(f'{h.OUT}/deadline_check_{stage}.csv', index=False, float_format='%.5g')
print(r.to_string())
