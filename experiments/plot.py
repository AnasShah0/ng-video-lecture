"""
Plot val (solid) and train (dashed) loss curves for one or more runs from experiments/runs/<run>.json.

  python experiments/plot.py r00_baseline r00_seed2 --out experiments/plots/phase1_baseline.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EXP = os.path.dirname(os.path.abspath(__file__))

p = argparse.ArgumentParser()
p.add_argument('runs', nargs='+')
p.add_argument('--out', required=True)
p.add_argument('--metric', default='loss', choices=['loss', 'bpc'])
p.add_argument('--ymax', type=float, default=2.5)
args = p.parse_args()

fig, ax = plt.subplots(figsize=(8, 5))
for i, run in enumerate(args.runs):
    with open(os.path.join(EXP, 'runs', f'{run}.json'), encoding='utf-8') as f:
        r = json.load(f)
    steps = [c['step'] for c in r['curve']]
    color = f'C{i}'
    if args.metric == 'loss':
        ax.plot(steps, [c['val_loss'] for c in r['curve']], color=color, label=f"{run} val (best {r['best']['val_loss']:.3f})")
        ax.plot(steps, [c['train_loss'] for c in r['curve']], color=color, ls='--', alpha=0.6, label=f'{run} train')
    else:
        ax.plot(steps, [c['val_bpc'] for c in r['curve']], color=color, label=f"{run} val bpc (best {r['best']['val_bpc']:.3f})")
    ax.axvline(r['best']['step'], color=color, ls=':', alpha=0.4)
ax.set_xlabel('step')
ax.set_ylabel('val bits per char' if args.metric == 'bpc' else 'cross-entropy loss (nats/token)')
ax.set_ylim(top=args.ymax)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
fig.tight_layout()
fig.savefig(args.out, dpi=120)
print('saved', args.out)
