"""
Average best val loss / bpc over seeds for groups of runs and compare to a reference group.

  python experiments/summarize.py --ref r00_baseline,r00_seed2,r00_seed3 --groups r01_gelu r02_rmsnorm
A group name G matches every runs/G_s*.json (one file per seed).
"""
import argparse
import glob
import json
import os
import statistics as st

EXP = os.path.dirname(os.path.abspath(__file__))


def load(paths):
    rs = []
    for path in paths:
        with open(path, encoding='utf-8') as f:
            rs.append(json.load(f))
    return rs


def stats(rs):
    v = [r['best']['val_loss'] for r in rs]
    b = [r['best']['val_bpc'] for r in rs]
    sd = st.stdev(v) if len(v) > 1 else 0.0
    return {'n': len(rs), 'params': rs[0]['params'], 'val': st.mean(v), 'sd': sd, 'bpc': st.mean(b),
            'step': st.mean(r['best']['step'] for r in rs), 'min': min(v), 'max': max(v),
            'train_time': st.mean(r['train_time_s'] for r in rs)}


p = argparse.ArgumentParser()
p.add_argument('--ref', required=True, help='comma-separated run names of the reference group')
p.add_argument('--groups', nargs='+', required=True)
args = p.parse_args()

ref = stats(load([os.path.join(EXP, 'runs', f'{r}.json') for r in args.ref.split(',')]))
rows = [('reference', ref)]
for g in args.groups:
    paths = sorted(glob.glob(os.path.join(EXP, 'runs', f'{g}_s*.json')))
    if paths:
        rows.append((g, stats(load(paths))))

print('| group | seeds | params | best val (mean ± sd) | min–max | Δ vs ref | val bpc | best step | train time |')
print('|---|---|---|---|---|---|---|---|---|')
for name, s in rows:
    d = s['val'] - ref['val']
    print(f"| {name} | {s['n']} | {s['params'] / 1e6:.2f}M | {s['val']:.4f} ± {s['sd']:.4f} | {s['min']:.4f}–{s['max']:.4f} "
          f"| {d:+.4f} | {s['bpc']:.4f} | {s['step']:.0f} | {s['train_time'] / 60:.1f} min |")
