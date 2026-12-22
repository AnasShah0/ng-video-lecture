"""
Single entry point for every experiment. Every architecture / training choice is a flag,
so one run == one command. Each run appends a row to experiments/RESULTS.md and writes
its full config + loss curve to experiments/runs/<run>.json.

Fixed evaluation protocol (identical for every run):
  - the split is made on *characters*: the first 90% of the text is train, the last 10% is val,
    so the val text stays the same even when the tokenizer changes
  - val loss = mean cross-entropy over the WHOLE val set, cut into non-overlapping windows of
    block_size tokens (deterministic, no sampling noise)
  - bits-per-char = total val nats / number of val characters predicted / ln(2), so runs with
    different tokenizers are comparable
  - train loss = same computation on a fixed (seeded) random sample of train windows,
    as many windows as the val set has

Example (run 0, the Urdu baseline):
  python experiments/train.py --run r00_baseline --note "baseline: notebook gpt_urdu.ipynb settings"
"""
import argparse
import json
import math
import os
import time
from datetime import datetime

import torch
import torch.nn as nn
from torch.nn import functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, 'experiments')

# -----------------------------------------------------------------------------
# flags

p = argparse.ArgumentParser()
# run bookkeeping
p.add_argument('--run', required=True, help='run name, e.g. r00_baseline')
p.add_argument('--note', default='', help='one line on what changed vs the reference run')
p.add_argument('--no_log', action='store_true', help='do not append to RESULTS.md (smoke tests)')
p.add_argument('--save_ckpt', type=int, default=1, help='save best-val checkpoint to experiments/checkpoints/')
# data
p.add_argument('--data', default='data/urdu_books_pretrain.txt')
p.add_argument('--val_frac', type=float, default=0.1)
# model
p.add_argument('--n_layer', type=int, default=6)
p.add_argument('--n_head', type=int, default=6)
p.add_argument('--n_embd', type=int, default=384)
p.add_argument('--block_size', type=int, default=256)
p.add_argument('--dropout', type=float, default=0.2)
p.add_argument('--act', default='relu', choices=['relu', 'gelu', 'swiglu'], help='MLP type')
p.add_argument('--mlp_hidden', type=int, default=0, help='MLP hidden size; 0 = 4*n_embd (relu/gelu) or 8/3*n_embd rounded to 64 (swiglu, same params)')
p.add_argument('--norm', default='layernorm', choices=['layernorm', 'rmsnorm'])
p.add_argument('--pos', default='learned', choices=['learned', 'rope'])
p.add_argument('--tie', type=int, default=0, help='1 = share the token embedding with the output layer')
p.add_argument('--arch', default='gpt', choices=['gpt', 'loop', 'hourglass'],
               help='gpt = n_layer distinct blocks; loop = n_unique blocks repeated --loops times; '
                    'hourglass = blocks applied at char, 2x and 4x... pooled resolutions (--levels)')
p.add_argument('--n_unique', type=int, default=2, help='loop/hourglass: distinct blocks applied per loop/visit')
p.add_argument('--loops', type=int, default=3, help='loop: number of passes through the n_unique blocks')
p.add_argument('--levels', type=int, default=2, help='hourglass: number of 2x poolings')
p.add_argument('--hg_tied', type=int, default=1, help='hourglass: 1 = same blocks and projections at every resolution')
p.add_argument('--init', default='normal', choices=['normal', 'nanogpt'],
               help='normal = N(0, 0.02) everywhere (notebook); nanogpt = also scale residual projections by 1/sqrt(2*n_layer)')
# optimization
p.add_argument('--batch_size', type=int, default=64)
p.add_argument('--max_iters', type=int, default=5000)
p.add_argument('--lr', type=float, default=3e-4)
p.add_argument('--weight_decay', type=float, default=0.01, help='torch AdamW default, applied to all params like the notebook')
p.add_argument('--beta1', type=float, default=0.9)
p.add_argument('--beta2', type=float, default=0.999)
p.add_argument('--schedule', default='constant', choices=['constant', 'cosine'], help='LR schedule (cosine decays over max_iters)')
p.add_argument('--warmup', type=int, default=0, help='linear LR warmup steps')
p.add_argument('--min_lr_frac', type=float, default=0.1, help='cosine floor as a fraction of --lr')
p.add_argument('--input_noise', type=float, default=0.0, help='prob. of replacing each INPUT char with a random char (targets stay clean)')
# eval / system
p.add_argument('--patience', type=int, default=0, help='stop after this many evals without a new best val (0 = never); '
               'with a constant LR this only cuts the run short, it does not change the trajectory')
p.add_argument('--eval_interval', type=int, default=250)
p.add_argument('--eval_seed', type=int, default=1234, help='seed for the fixed train-eval windows (never change)')
p.add_argument('--seed', type=int, default=1337)
p.add_argument('--dtype', default='bf16', choices=['fp32', 'bf16'])
p.add_argument('--eval_legacy', default='', help='only evaluate a notebook-format checkpoint (read-only) and exit')
p.add_argument('--init_ckpt', default='', help='start training from this train.py checkpoint (e.g. to continue at a longer --block_size; RoPE only)')
p.add_argument('--leak_test', action='store_true', help='check the model is causal (no peeking at future chars) and exit')
p.add_argument('--load_ckpt', default='', help='only evaluate a train.py checkpoint (flags must match its architecture) and exit')
p.add_argument('--dump_val_probs', default='', help='with --load_ckpt: save next-char probabilities for every val target (eval-window order) to this .pt file')
args = p.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
autocast = torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=(args.dtype == 'bf16'))

# -----------------------------------------------------------------------------
# data + tokenizer (character level; vocab from the whole file, as in the notebook)

with open(os.path.join(ROOT, args.data), 'r', encoding='utf-8') as f:
    text = f.read()
split_at = int((1 - args.val_frac) * len(text))
train_text, val_text = text[:split_at], text[split_at:]

chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join(itos[i] for i in l)
token_chars = torch.ones(vocab_size, dtype=torch.long)  # characters covered by each token (1 for char-level)

train_data = torch.tensor(encode(train_text), dtype=torch.long, device=device)
val_data = torch.tensor(encode(val_text), dtype=torch.long, device=device)
token_chars = token_chars.to(device)

# -----------------------------------------------------------------------------
# model (same math as gpt_urdu.ipynb; attention heads fused into one matmul): see model.py

from model import GPT, legacy_to_new  # noqa: E402

# -----------------------------------------------------------------------------
# fixed evaluation

T = args.block_size
n_val_windows = (len(val_data) - 1) // T
val_starts = torch.arange(n_val_windows, device=device) * T
g_eval = torch.Generator().manual_seed(args.eval_seed)
train_eval_starts = torch.randint(len(train_data) - T, (n_val_windows,), generator=g_eval).to(device)
offsets = torch.arange(T, device=device)


def windows(data, starts):
    ix = starts[:, None] + offsets
    return data[ix], data[ix + 1]


@torch.no_grad()
def evaluate(model):
    """Returns {split: (mean loss per token, bits per char)} on the fixed eval windows."""
    model.eval()
    out = {}
    for split, data, starts in (('train', train_data, train_eval_starts), ('val', val_data, val_starts)):
        nats, ntok, nchar = 0.0, 0, 0
        for i in range(0, len(starts), args.batch_size):
            X, Y = windows(data, starts[i:i + args.batch_size])
            with autocast:
                _, loss = model(X, Y, reduction='sum')
            nats += loss.item()
            ntok += Y.numel()
            nchar += token_chars[Y].sum().item()
        out[split] = (nats / ntok, nats / nchar / math.log(2))
    model.train()
    return out


class Cfg:
    pass

cfg = Cfg()
for k in ('n_layer', 'n_head', 'n_embd', 'block_size', 'dropout', 'act', 'mlp_hidden', 'norm', 'pos', 'tie', 'init',
          'arch', 'n_unique', 'loops', 'levels', 'hg_tied'):
    setattr(cfg, k, getattr(args, k))
cfg.vocab_size = vocab_size

torch.manual_seed(args.seed)
model = GPT(cfg).to(device)
if args.init_ckpt:
    assert args.pos == 'rope' or args.block_size <= 256, 'a longer context than pretraining needs RoPE'
    model.load_state_dict(torch.load(os.path.join(ROOT, args.init_ckpt), map_location=device)['model'])
n_params = sum(p.numel() for p in model.parameters())

print(f'run {args.run} | vocab {vocab_size} | train tokens {len(train_data):,} | val tokens {len(val_data):,} '
      f'| val windows {n_val_windows} | params {n_params:,}')

if args.leak_test:
    # causality check: changing input position t must not change the logits at positions < t
    model.eval()
    with torch.no_grad():
        x = torch.randint(vocab_size, (4, T), device=device)
        base_logits, _ = model(x)
        worst = 0.0
        for t in [1, 2, 3, 5, 64, 127, 128, 129, 200, T - 1]:
            x2 = x.clone()
            x2[:, t] = (x2[:, t] + 1) % vocab_size
            l2, _ = model(x2)
            worst = max(worst, (l2[:, :t] - base_logits[:, :t]).abs().max().item())
    print(f'leak test: max change in logits before the perturbed position = {worst:.2e} ({"OK" if worst < 1e-4 else "LEAK"})')
    raise SystemExit

if args.eval_legacy:
    sd = torch.load(os.path.join(ROOT, args.eval_legacy), map_location=device)
    model.load_state_dict(legacy_to_new(sd, args.n_layer, args.n_head))
    r = evaluate(model)
    print(f"{args.eval_legacy}: train loss {r['train'][0]:.4f} | val loss {r['val'][0]:.4f} | val bpc {r['val'][1]:.4f}")
    raise SystemExit

if args.load_ckpt:
    model.load_state_dict(torch.load(os.path.join(ROOT, args.load_ckpt), map_location=device)['model'])
    r = evaluate(model)
    print(f"{args.load_ckpt}: train loss {r['train'][0]:.4f} | val loss {r['val'][0]:.4f} | val bpc {r['val'][1]:.4f}")
    if args.dump_val_probs:
        model.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, n_val_windows, args.batch_size):
                X, _ = windows(val_data, val_starts[i:i + args.batch_size])
                with autocast:
                    logits, _ = model(X)
                probs.append(F.softmax(logits.float(), dim=-1).view(-1, vocab_size).cpu())
        torch.save({'probs': torch.cat(probs), 'val_starts': val_starts.cpu(), 'block_size': T}, os.path.join(ROOT, args.dump_val_probs))
        print('saved', args.dump_val_probs)
    raise SystemExit

# -----------------------------------------------------------------------------
# training

optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2),
                              weight_decay=args.weight_decay)
g_train = torch.Generator().manual_seed(args.seed)
tokens_per_step = args.batch_size * T

ckpt_dir = os.path.join(EXP, 'checkpoints')
runs_dir = os.path.join(EXP, 'runs')
os.makedirs(ckpt_dir, exist_ok=True)
os.makedirs(runs_dir, exist_ok=True)
ckpt_path = os.path.join(ckpt_dir, f'{args.run}.pt')

curve = []
best = {'val_loss': float('inf')}
train_time = 0.0
t_start = time.time()
for step in range(args.max_iters + 1):
    if step % args.eval_interval == 0 or step == args.max_iters:
        r = evaluate(model)
        curve.append({'step': step, 'train_loss': r['train'][0], 'val_loss': r['val'][0], 'val_bpc': r['val'][1]})
        flag = ''
        if r['val'][0] < best['val_loss']:
            best = dict(curve[-1])
            flag = ' *'
            if args.save_ckpt:
                torch.save({'model': model.state_dict(), 'args': vars(args), 'chars': chars, 'step': step}, ckpt_path)
        print(f"step {step:5d} | train {r['train'][0]:.4f} | val {r['val'][0]:.4f} | val bpc {r['val'][1]:.4f} "
              f"| {train_time:6.1f}s{flag}", flush=True)
        if args.patience and (step - best['step']) >= args.patience * args.eval_interval:
            print(f'early stop: no new best val for {args.patience} evals')
            break
    if step == args.max_iters:
        break

    if device == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()
    if args.schedule == 'cosine' or args.warmup:
        if step < args.warmup:
            lr = args.lr * (step + 1) / args.warmup
        elif args.schedule == 'cosine':
            frac = (step - args.warmup) / max(1, args.max_iters - args.warmup)
            lr = args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * frac)))
        else:
            lr = args.lr
        for group in optimizer.param_groups:
            group['lr'] = lr
    ix = torch.randint(len(train_data) - T, (args.batch_size,), generator=g_train).to(device)
    xb, yb = windows(train_data, ix)
    if args.input_noise > 0:
        noise = torch.rand(xb.shape, generator=g_train).to(device) < args.input_noise
        rand_tok = torch.randint(vocab_size, xb.shape, generator=g_train).to(device)
        xb = torch.where(noise, rand_tok, xb)
    with autocast:
        _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if device == 'cuda':
        torch.cuda.synchronize()
    train_time += time.time() - t0

wall = time.time() - t_start
result = {
    'run': args.run, 'note': args.note, 'date': datetime.now().isoformat(timespec='seconds'),
    'params': n_params, 'vocab_size': vocab_size, 'tokens_per_step': tokens_per_step,
    'steps_run': step, 'tokens_total': tokens_per_step * step, 'tokens_at_best': tokens_per_step * best['step'],
    'train_time_s': train_time, 'wall_time_s': wall, 'best': best, 'final': curve[-1],
    'args': vars(args), 'curve': curve,
}
with open(os.path.join(runs_dir, f'{args.run}.json'), 'w', encoding='utf-8') as f:
    json.dump(result, f, indent=1, ensure_ascii=False)

print(f"best val {best['val_loss']:.4f} (bpc {best['val_bpc']:.4f}) at step {best['step']} | "
      f"train time {train_time:.0f}s | wall {wall:.0f}s")

if not args.no_log:
    path = os.path.join(EXP, 'RESULTS.md')
    if not os.path.exists(path):
        with open(path, 'w', encoding='utf-8') as f:
            f.write('# Experiment results\n\n'
                    'Rows are appended automatically by `experiments/train.py` at the end of each run; '
                    'full config and loss curve in `experiments/runs/<run>.json`.\n\n'
                    '| run | params | tokens seen (at best / total) | train time | best val loss (step) '
                    '| val bpc | train loss @best | final val | what changed |\n'
                    '|---|---|---|---|---|---|---|---|---|\n')
    fmt_tok = lambda n: f'{n / 1e6:.1f}M'
    with open(path, 'a', encoding='utf-8') as f:
        f.write(f"| {args.run} | {n_params / 1e6:.2f}M | {fmt_tok(result['tokens_at_best'])} / {fmt_tok(result['tokens_total'])} "
                f"| {train_time / 60:.1f} min | {best['val_loss']:.4f} ({best['step']}) | {best['val_bpc']:.4f} "
                f"| {best['train_loss']:.4f} | {curve[-1]['val_loss']:.4f} | {args.note} |\n")
