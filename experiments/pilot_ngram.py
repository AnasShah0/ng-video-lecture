"""
Pilot for "corpus attention": does exact-match lookup in the TRAINING text carry information about the val text
that a trained model does not already have?

1. Index the train split (first 90% of chars) by exact n-gram contexts, n in NS (rolling 64-bit hashes).
2. For every val target (same non-overlapping 256-char windows as train.py), find the longest context suffix
   (only characters inside the same window, like the model) that occurs in the train text, and take the
   distribution of the characters that followed it there (an "infini-gram" estimate, Liu et al. 2024).
3. Mix with the model: p = (1 - lam) * p_model + lam * p_ngram, one lam per match-length bucket.
   lam is fitted on one half of the val windows and scored on the other half (and vice versa), so it is not tuned on the
   numbers it is scored on.
If the mix lowers val bits-per-char clearly, the train text holds usable information that the model failed to absorb,
and a learned lookup layer has something to gain. If not, the idea is unlikely to pay off as val loss.

  python experiments/pilot_ngram.py --probs experiments/pilot/val_probs_L6_C192.pt
"""
import argparse
import math
import os

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser()
p.add_argument('--probs', required=True, help='file from train.py --load_ckpt ... --dump_val_probs')
p.add_argument('--data', default='data/urdu_books_pretrain.txt')
p.add_argument('--val_frac', type=float, default=0.1)
args = p.parse_args()

NS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32]
BUCKETS = [(0, 0), (1, 3), (4, 5), (6, 7), (8, 11), (12, 15), (16, 23), (24, 32)]  # by longest match length

with open(os.path.join(ROOT, args.data), encoding='utf-8') as f:
    text = f.read()
chars = sorted(set(text))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
split_at = int((1 - args.val_frac) * len(text))
train = np.array([stoi[c] for c in text[:split_at]], dtype=np.uint64)
val = np.array([stoi[c] for c in text[split_at:]], dtype=np.uint64)

B = np.uint64(1000003)


def prefix_hash(a):
    h = np.zeros(len(a) + 1, dtype=np.uint64)
    pw = np.ones(len(a) + 1, dtype=np.uint64)
    with np.errstate(over='ignore'):
        for i in range(len(a)):  # 1M python steps, a few seconds
            h[i + 1] = h[i] * B + a[i] + np.uint64(1)
            pw[i + 1] = pw[i] * B
    return h, pw


def sub_hash(h, pw, start, n):
    with np.errstate(over='ignore'):
        return h[start + n] - h[start] * pw[n]


print('hashing...')
ht, pwt = prefix_hash(train)
hv, pwv = prefix_hash(val)

# index: for each n, sorted (context hash, next char) over train positions
index = {}
for n in NS:
    starts = np.arange(0, len(train) - n)  # context train[s:s+n], next char train[s+n]
    keys = sub_hash(ht, pwt, starts, n)
    nxt = train[starts + n].astype(np.int64)
    order = np.lexsort((nxt, keys))
    index[n] = (keys[order], nxt[order])

# val targets in train.py order: window j covers val[s:s+T+1], target val[s+1+i] with context val[s:s+1+i]
d = torch.load(os.path.join(ROOT, args.probs))
pm = d['probs'].double().numpy()
T = d['block_size']
starts_v = d['val_starts'].numpy()
pos = (starts_v[:, None] + 1 + np.arange(T)[None, :]).reshape(-1)  # target positions in val
ctx_len = np.tile(np.arange(1, T + 1), len(starts_v))              # chars of context inside the window
win = np.repeat(np.arange(len(starts_v)), T)
tgt = val[pos].astype(np.int64)
N = len(pos)
assert pm.shape == (N, V)

best_n = np.zeros(N, dtype=np.int64)
lo_best = np.zeros(N, dtype=np.int64)
hi_best = np.zeros(N, dtype=np.int64)
for n in NS:
    ok = ctx_len >= n
    q = sub_hash(hv, pwv, pos[ok] - n, n)
    keys, _ = index[n]
    lo = np.searchsorted(keys, q, 'left')
    hi = np.searchsorted(keys, q, 'right')
    found = hi > lo
    idx = np.where(ok)[0][found]
    best_n[idx], lo_best[idx], hi_best[idx] = n, lo[found], hi[found]

pn = np.zeros((N, V))
for i in np.where(best_n > 0)[0]:
    _, nxt = index[best_n[i]]
    c = np.bincount(nxt[lo_best[i]:hi_best[i]], minlength=V)
    pn[i] = c / c.sum()
pn[best_n == 0] = 1.0 / V

bucket = np.zeros(N, dtype=np.int64)
for b, (a, z) in enumerate(BUCKETS):
    bucket[(best_n >= a) & (best_n <= z)] = b

ln2 = math.log(2)
model_p = pm[np.arange(N), tgt]
ngram_p = pn[np.arange(N), tgt]
LAMS = np.linspace(0, 0.95, 39)


def bits(mask, lam_per_bucket):
    lam = lam_per_bucket[bucket[mask]]
    return -np.log((1 - lam) * model_p[mask] + lam * ngram_p[mask] + 1e-12).sum() / ln2


halves = [win % 2 == 0, win % 2 == 1]
total_bits_mix, fitted = 0.0, []
for fit_half, eval_half in ((halves[0], halves[1]), (halves[1], halves[0])):
    lam_b = np.zeros(len(BUCKETS))
    for b in range(len(BUCKETS)):
        m = fit_half & (bucket == b)
        if m.sum() == 0:
            continue
        scores = [-np.log((1 - l) * model_p[m] + l * ngram_p[m] + 1e-12).sum() for l in LAMS]
        lam_b[b] = LAMS[int(np.argmin(scores))]
    fitted.append(lam_b)
    total_bits_mix += bits(eval_half, lam_b)

bpc_model = -np.log(model_p + 1e-12).sum() / ln2 / N
bpc_ngram = -np.log(np.maximum(ngram_p, 1e-12)).sum() / ln2 / N
bpc_mix = total_bits_mix / N
print(f'\nval targets: {N:,}')
print(f'model alone           : {bpc_model:.4f} bpc  ({bpc_model * ln2:.4f} nats)')
print(f'n-gram lookup alone   : {bpc_ngram:.4f} bpc  (zero-probability targets clipped at 1e-12)')
print(f'mix (cross-fitted lam): {bpc_mix:.4f} bpc  ({bpc_mix * ln2:.4f} nats)  -> change {bpc_mix - bpc_model:+.4f} bpc')
print('\nper match-length bucket (lam fitted on even windows / odd windows):')
print('bucket      share   model bpc  ngram top1 acc  model top1 acc  lam')
for b, (a, z) in enumerate(BUCKETS):
    m = bucket == b
    if m.sum() == 0:
        continue
    mb = -np.log(model_p[m]).mean() / ln2
    acc_n = (pn[m].argmax(1) == tgt[m]).mean()
    acc_m = (pm[m].argmax(1) == tgt[m]).mean()
    print(f'{a:>2}-{z:<2} chars  {m.mean():6.1%}  {mb:9.3f}  {acc_n:14.1%}  {acc_m:14.1%}  {fitted[0][b]:.2f}/{fitted[1][b]:.2f}')
