"""
Best val loss vs parameter count, one line per architecture, mean over seeds (dots = individual seeds).

  python experiments/plot_params.py --out experiments/plots/phase2_val_vs_params.png
"""
import argparse
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EXP = os.path.dirname(os.path.abspath(__file__))

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
args = p.parse_args()

# architecture -> list of glob patterns; the full-size points come from Phase 1 / 2b
SERIES = {
    'baseline (learned pos + LayerNorm)': ['r00_*.json', 'r11_base_*.json'],
    'RoPE + RMSNorm': ['r07_rope_rms_*.json', 'r10_new_*.json'],
}

fig, ax = plt.subplots(figsize=(8, 5))
ref = None
for i, (label, pats) in enumerate(SERIES.items()):
    by_params = defaultdict(list)
    for pat in pats:
        for path in glob.glob(os.path.join(EXP, 'runs', pat)):
            with open(path, encoding='utf-8') as f:
                r = json.load(f)
            by_params[r['params']].append(r['best']['val_loss'])
    xs = sorted(by_params)
    means = [st.mean(by_params[x]) for x in xs]
    if label.startswith('baseline'):
        ref = st.mean(by_params[max(xs)])
    ax.plot([x / 1e6 for x in xs], means, marker='o', color=f'C{i}', label=label)
    for x in xs:
        ax.scatter([x / 1e6] * len(by_params[x]), by_params[x], color=f'C{i}', s=10, alpha=0.4)
if ref is not None:
    ax.axhline(ref, color='gray', ls='--', lw=1, label=f'run 0 baseline, 10.8M ({ref:.3f})')
ax.set_xscale('log')
ax.set_xlabel('parameters (millions, log scale)')
ax.set_ylabel('best val loss (nats/char)')
ax.set_title('Urdu char-level GPT: best val loss vs model size')
ax.grid(alpha=0.3, which='both')
ax.legend(fontsize=8)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
fig.tight_layout()
fig.savefig(args.out, dpi=120)
print('saved', args.out)
