"""
Phase 5: retrieval-augmented Q&A about the two books.

The model does not look anything up itself: a BM25 search program picks passages from the books, they are put in front of
the question as plain text, and the model is fine-tuned to write the answer.

  sample:   سوال: <question>\nمتن: <passage 1>\nمتن: <passage 2>\nجواب: <answer>\n
  no-retrieval control:   سوال: <question>\nجواب: <answer>\n          (same model, same training, no passages)

Loss is on the answer characters (and the closing newline) only.
Splits:
  - train: data/urdu_qa_train.txt minus a dev split
  - dev:   ~8% of train answers, held out as whole paraphrase groups (all questions sharing one answer), used for early stopping
  - test:  data/urdu_qa_val.txt (886 pairs, never seen in any wording); scored once, at the end

  python experiments/rag.py --mode retrieval_stats
  python experiments/rag.py --mode train --run q01_rag_k2 --k 2
  python experiments/rag.py --mode train --run q00_noret --k 0
  python experiments/rag.py --mode eval_legacy                     # checkpoints/gpt_urdu_qa_v2.pt, read-only
  python experiments/rag.py --mode eval_retrieval_only             # no model: best sentence of the top passage
"""
import argparse
import collections
import json
import math
import os
import random
import re
import sys
import time

import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, legacy_to_new  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, 'experiments')
OUT = os.path.join(EXP, 'rag')

p = argparse.ArgumentParser()
p.add_argument('--mode', required=True, choices=['retrieval_stats', 'train', 'eval_legacy', 'eval_retrieval_only', 'check_gen', 'demo'])
p.add_argument('--ask', action='append', default=[], help='demo: a question to ask (repeatable); default = 2 test questions')
p.add_argument('--ckpt', default='', help='check_gen: a rag.py checkpoint')
p.add_argument('--run', default='')
p.add_argument('--note', default='')
p.add_argument('--k', type=int, default=2, help='passages per question (0 = no-retrieval control)')
p.add_argument('--passage_chars', type=int, default=300)
p.add_argument('--init_ckpt', default='experiments/checkpoints/ckpt_L6_C192_s1337.pt')
p.add_argument('--n_layer', type=int, default=6)
p.add_argument('--n_head', type=int, default=3)
p.add_argument('--n_embd', type=int, default=192)
p.add_argument('--block_size', type=int, default=1024)
p.add_argument('--dropout', type=float, default=0.2)
p.add_argument('--lr', type=float, default=2e-4)
p.add_argument('--weight_decay', type=float, default=0.1)
p.add_argument('--batch_size', type=int, default=32)
p.add_argument('--max_iters', type=int, default=8000)
p.add_argument('--warmup', type=int, default=100)
p.add_argument('--eval_interval', type=int, default=250)
p.add_argument('--patience', type=int, default=6)
p.add_argument('--seed', type=int, default=1337)
p.add_argument('--max_answer_chars', type=int, default=260)
p.add_argument('--train_oracle', type=int, default=0, help='1 = training passages always include the answer-matching passage')
p.add_argument('--gen_batch', type=int, default=64, help='questions decoded together at test time')
p.add_argument('--copy', type=int, default=0, help='1 = add the pointer/copy head (CopyHead)')
p.add_argument('--n_test', type=int, default=0, help='score only the first N test questions (0 = all 886)')
args = p.parse_args()

device = 'cuda'
autocast = torch.autocast(device_type='cuda', dtype=torch.bfloat16)
os.makedirs(OUT, exist_ok=True)

# -----------------------------------------------------------------------------
# data

with open(os.path.join(ROOT, 'data/urdu_books_pretrain.txt'), encoding='utf-8') as f:
    books = f.read()
chars = sorted(set(books))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join(itos[i] for i in l)


def read_pairs(name):
    with open(os.path.join(ROOT, 'data', name), encoding='utf-8') as f:
        return [(q.strip(), a.strip()) for q, a in re.findall(r'سوال: (.+?)\nجواب: (.+)', f.read())]


train_pairs = read_pairs('urdu_qa_train.txt')
test_pairs = read_pairs('urdu_qa_val.txt')

# dev = whole answer groups (paraphrases of one question share the answer), so no rewording leaks from train into dev
answers = sorted(set(a for _, a in train_pairs))
random.Random(0).shuffle(answers)
dev_answers = set(answers[:int(0.08 * len(answers))])
dev_pairs = [qa for qa in train_pairs if qa[1] in dev_answers]
train_pairs = [qa for qa in train_pairs if qa[1] not in dev_answers]

# -----------------------------------------------------------------------------
# passages + BM25

DIACRITICS = re.compile('[ً-ٰٟ]')


def words(s):
    return re.findall(r'\w+', DIACRITICS.sub('', s))


def make_passages(text, max_chars):
    """Sentences packed into passages of <= max_chars, consecutive passages share one sentence."""
    sents = []
    for line in text.split('\n'):
        line = line.strip()
        if line:
            sents += [s.strip() for s in re.split(r'(?<=[۔؟!])\s+', line) if s.strip()]
    passages, cur = [], []
    for s in sents:
        if cur and len(' '.join(cur + [s])) > max_chars:
            passages.append(' '.join(cur))
            cur = [cur[-1]] if len(cur[-1]) + len(s) < max_chars else []
        cur.append(s)
    if cur:
        passages.append(' '.join(cur))
    return [p_[:max_chars] for p_ in passages]


passages = make_passages(books, args.passage_chars)
doc_words = [words(p_) for p_ in passages]
df = collections.Counter(w for d in doc_words for w in set(d))
N = len(passages)
idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
avgdl = sum(len(d) for d in doc_words) / N
tf = [collections.Counter(d) for d in doc_words]
inverted = collections.defaultdict(list)
for i, d in enumerate(tf):
    for w in d:
        inverted[w].append(i)


def bm25(query, k=2, k1=1.5, b=0.75):
    scores = collections.defaultdict(float)
    for w in set(words(query)):
        if w not in idf:
            continue
        for i in inverted[w]:
            f_ = tf[i][w]
            scores[i] += idf[w] * f_ * (k1 + 1) / (f_ + k1 * (1 - b + b * len(doc_words[i]) / avgdl))
    return [i for i, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]]


def answer_recall(answer, pids):
    """Share of the answer's content words (len > 2) that appear in the retrieved passages: a proxy for retrieval hit."""
    aw = [w for w in words(answer) if len(w) > 2]
    if not aw:
        return 1.0
    pw = set(w for i in pids for w in doc_words[i])
    return sum(w in pw for w in aw) / len(aw)

# -----------------------------------------------------------------------------
# metrics

def norm(s):
    return ' '.join(words(s))


def f1(pred, gold):
    common = collections.Counter(pred) & collections.Counter(gold)
    n = sum(common.values())
    if n == 0:
        return 0.0
    pr, rc = n / len(pred), n / len(gold)
    return 2 * pr * rc / (pr + rc)


def score(pred, gold):
    pn, gn = norm(pred), norm(gold)
    return {'em': float(pn == gn), 'word_f1': f1(pn.split(), gn.split()) if pn and gn else 0.0,
            'char_f1': f1(list(pn.replace(' ', '')), list(gn.replace(' ', ''))) if pn and gn else 0.0}


def summarize(rows):
    return {m: sum(r[m] for r in rows) / len(rows) for m in ('em', 'word_f1', 'char_f1')}

# -----------------------------------------------------------------------------
# prompts

def prompt_for(q, k, pids=None):
    s = f'سوال: {q}\n'
    if k:
        budget = args.block_size - len(s) - len('جواب: ') - args.max_answer_chars - 2
        per = max(50, budget // k - len('متن: \n'))
        for i in (pids if pids is not None else bm25(q, k)):
            s += f'متن: {passages[i][:per]}\n'
    return s + 'جواب: '


def train_pids(q, a, k, rng):
    """Training-time passages: BM25 on the question, but with --train_oracle one slot (random position) is replaced by the
    passage that best matches the ANSWER, so the model learns that the answer is in the passages. Test/dev never see this."""
    pids = bm25(q, k)
    if args.train_oracle and k:
        o = bm25(a, 1)
        if o and o[0] not in pids:
            pids = pids[:k - 1] if len(pids) >= k else pids
            pids.insert(rng.randrange(len(pids) + 1), o[0])
    return pids


def make_examples(pairs, k, oracle_rng=None):
    xs = []
    for q, a in pairs:
        pids = train_pids(q, a, k, oracle_rng) if (k and oracle_rng is not None) else None
        pr, ans = prompt_for(q, k, pids), a[:args.max_answer_chars] + '\n'
        ids = encode(pr + ans)
        tgt = [-1] * (len(pr) - 1) + encode(ans)  # predict only the answer chars (shifted by one)
        xs.append((ids[:-1][:args.block_size], tgt[:args.block_size]))
    return xs


def batches(xs, bs, shuffle, rng):
    order = list(range(len(xs)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), bs):
        chunk = [xs[j] for j in order[i:i + bs]]
        L = max(len(x) for x, _ in chunk)
        X = torch.zeros(len(chunk), L, dtype=torch.long)
        Y = torch.full((len(chunk), L), -1, dtype=torch.long)
        for r, (x, y) in enumerate(chunk):
            X[r, :len(x)] = torch.tensor(x)
            Y[r, :len(y)] = torch.tensor(y)
        yield X.to(device), Y.to(device)


class CopyHead(torch.nn.Module):
    """Pointer / copy mechanism (pointer-generator style) on top of the LM.
    At position t, attend over earlier positions j < t using the final hidden states; the attended position "votes" for the
    character that FOLLOWS it in the input (x[j+1], an explicit induction step). A sigmoid gate g mixes:
        p(c) = g * softmax(lm_logits)(c) + (1 - g) * sum_j a_tj [x[j+1] == c]
    Only inputs up to position t are used, so the model stays causal."""

    def __init__(self, C, V, d=64):
        super().__init__()
        self.q = torch.nn.Linear(C, d, bias=False)
        self.k = torch.nn.Linear(C, d, bias=False)
        self.g = torch.nn.Linear(C, 1)
        self.V, self.d = V, d

    def forward(self, h, idx, logits, valid=None):
        T = h.size(1)
        s = (self.q(h).float() @ self.k(h).float().transpose(1, 2)) / math.sqrt(self.d)       # (B, T, T)
        allowed = torch.ones(T, T, dtype=torch.bool, device=h.device).tril(-1)[None]
        if valid is not None:                                                                  # ignore left padding
            allowed = allowed & valid[:, None, :]
        s = s.masked_fill(~allowed, float('-inf'))
        a = torch.softmax(s, dim=-1).nan_to_num(0.0)                                          # row 0 has no source
        nxt = F.pad(F.one_hot(idx[:, 1:], self.V).float(), (0, 0, 0, 1))                     # nxt[j] = onehot(x[j+1])
        g = torch.sigmoid(self.g(h).float())
        p = g * torch.softmax(logits.float(), dim=-1) + (1 - g) * (a @ nxt)
        return torch.log(p + 1e-9)


COPY = None  # set to a CopyHead when --copy 1


def hidden(model, idx, valid=None):
    x = model.wte(idx)
    if model.wpe is not None:
        x = x + model.wpe(torch.arange(idx.size(1), device=idx.device))
    mask = None
    if valid is not None:
        # left-padded batch: attend causally to real tokens only; every position may also attend to itself, so pad rows
        # never get an all-masked softmax (NaN). Real tokens never see pads. With RoPE only relative positions matter,
        # so left padding does not change the result.
        T = idx.size(1)
        causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
        mask = ((causal[None] & valid[:, None, :]) | torch.eye(T, dtype=torch.bool, device=idx.device)[None])[:, None]
    for block in model.blocks:
        x = block(x, mask)
    return model.ln_f(x)


def logp(model, X, valid=None):
    """Log-probabilities of the next character, (B, T, V). `valid` (B, T) marks real tokens in a left-padded batch."""
    with autocast:
        if COPY is None and valid is None:
            logits, _ = model(X)
            return F.log_softmax(logits.float(), dim=-1)
        h = hidden(model, X, valid)
        logits = model.lm_head(h)
    if COPY is None:
        return F.log_softmax(logits.float(), dim=-1)
    return COPY(h, X, logits, valid)


def loss_on(model, X, Y):
    lp = logp(model, X)
    return F.nll_loss(lp.view(-1, lp.size(-1)), Y.view(-1), ignore_index=-1)


@torch.no_grad()
def answer_loss(model, xs):
    model.eval()
    if COPY is not None:
        COPY.eval()
    tot, n = 0.0, 0
    for X, Y in batches(xs, args.batch_size, False, None):
        lp = logp(model, X)
        tot += F.nll_loss(lp.view(-1, lp.size(-1)), Y.view(-1), ignore_index=-1, reduction='sum').item()
        n += (Y != -1).sum().item()
    model.train()
    return tot / n


@torch.no_grad()
def generate(model, prompt, block):
    model.eval()
    idx = torch.tensor([encode(prompt)], device=device)
    out = []
    for _ in range(args.max_answer_chars):
        nxt = int(logp(model, idx[:, -block:])[0, -1].argmax())
        if itos[nxt] == '\n':
            if not out:  # skip a leading newline, like ask() in the notebook
                idx = torch.cat([idx, torch.tensor([[nxt]], device=device)], dim=1)
                continue
            break
        out.append(nxt)
        idx = torch.cat([idx, torch.tensor([[nxt]], device=device)], dim=1)
    return decode(out)


@torch.no_grad()
def generate_batch(model, prompts, block):
    """Greedy decoding for many prompts at once (left padding + attention mask). Same rules as generate()."""
    model.eval()
    B = len(prompts)
    L = max(len(p_) for p_ in prompts)
    idx = torch.zeros(B, L, dtype=torch.long, device=device)
    valid = torch.zeros(B, L, dtype=torch.bool, device=device)
    for r, p_ in enumerate(prompts):
        idx[r, L - len(p_):] = torch.tensor(encode(p_), device=device)
        valid[r, L - len(p_):] = True
    out = [[] for _ in range(B)]
    done = [False] * B
    nl = stoi['\n']
    for _ in range(args.max_answer_chars + 1):
        nxt = logp(model, idx[:, -block:], valid[:, -block:])[:, -1].argmax(-1).tolist()
        for r in range(B):
            if done[r]:
                continue
            if nxt[r] == nl:
                if out[r]:
                    done[r] = True
                continue                     # a leading newline is skipped but kept in the context, like generate()
            out[r].append(nxt[r])
            if len(out[r]) >= args.max_answer_chars:
                done[r] = True
        if all(done):
            break
        idx = torch.cat([idx, torch.tensor(nxt, device=device)[:, None]], dim=1)
        valid = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool, device=device)], dim=1)
    return [decode(o) for o in out]


def run_test(model, k, block, tag, pairs=None):
    pairs = pairs if pairs is not None else (test_pairs[:args.n_test] if args.n_test else test_pairs)
    rows = []
    t0 = time.time()
    prompts = [prompt_for(q, k) if k else f'سوال: {q}\nجواب: ' for q, _ in pairs]
    if model.wpe is None:   # RoPE: batched decoding matches one-by-one decoding up to bf16 rounding
        preds = []
        for i in range(0, len(prompts), args.gen_batch):
            preds += generate_batch(model, prompts[i:i + args.gen_batch], block)
    else:                   # learned absolute positions (legacy model): left padding would shift positions
        preds = [generate(model, p_, block) for p_ in prompts]
    for (q, a), pred in zip(pairs, preds):
        rows.append({'q': q, 'gold': a, 'pred': pred, **score(pred, a)})
    path = os.path.join(OUT, f'{tag}_test_predictions.jsonl')
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    s = summarize(rows)
    print(f"[{tag}] test ({len(rows)} q): EM {s['em']:.3f} | word F1 {s['word_f1']:.3f} | char F1 {s['char_f1']:.3f} "
          f"| {time.time() - t0:.0f}s | predictions -> {os.path.relpath(path, ROOT)}")
    return s, len(rows)


def log_row(tag, params, s, n, extra):
    path = os.path.join(EXP, 'RAG_RESULTS.md')
    if not os.path.exists(path):
        with open(path, 'w', encoding='utf-8') as f:
            f.write('# Phase 5: retrieval Q&A results\n\nRows appended by `experiments/rag.py`. Test = data/urdu_qa_val.txt '
                    '(886 pairs, never seen in any wording), greedy decoding, one answer line. Scores on normalized text '
                    '(diacritics and punctuation removed): EM = exact match, word F1 / char F1 = bag-of-words / bag-of-chars overlap '
                    'between prediction and gold answer. Predictions in `experiments/rag/<run>_test_predictions.jsonl`.\n\n'
                    '| run | params | test q | EM | word F1 | char F1 | details | what it is |\n|---|---|---|---|---|---|---|---|\n')
    with open(path, 'a', encoding='utf-8') as f:
        f.write(f"| {tag} | {params} | {n} | {s['em']:.3f} | {s['word_f1']:.3f} | {s['char_f1']:.3f} | {extra} | {args.note} |\n")

# -----------------------------------------------------------------------------

print(f'passages {N} (<= {args.passage_chars} chars) | train {len(train_pairs)} | dev {len(dev_pairs)} | test {len(test_pairs)}')

if args.mode == 'retrieval_stats':
    # settings are chosen on dev only (test is scored once per final config)
    for split, pairs in (('train[:2000]', train_pairs[:2000]), ('dev', dev_pairs)):
        for k in (1, 2, 3, 5):
            r = [answer_recall(a, bm25(q, k)) for q, a in pairs]
            print(f'{split} k={k}: mean answer-word recall {sum(r) / len(r):.3f} | share with recall >= 0.5: '
                  f'{sum(x >= 0.5 for x in r) / len(r):.3f}')
        r = [answer_recall(a, bm25(a, 1)) for q, a in pairs]
        print(f'{split} ORACLE (BM25 on the answer) k=1: mean recall {sum(r) / len(r):.3f} | share >= 0.5: '
              f'{sum(x >= 0.5 for x in r) / len(r):.3f}')
    q, a = dev_pairs[0]
    print('\nexample\nQ:', q, '\nA:', a)
    for i in bm25(q, 2):
        print('P:', passages[i])
    lens = [len(prompt_for(q, 2)) + len(a) for q, a in train_pairs[:500]]
    print('\nprompt+answer length (k=2): max', max(lens), 'mean', sum(lens) / len(lens))
    raise SystemExit

if args.mode == 'eval_retrieval_only':
    # no model: answer = the sentence of the top passage that shares the most words with the question
    pairs = test_pairs[:args.n_test] if args.n_test else test_pairs
    rows = []
    for q, a in pairs:
        top = passages[bm25(q, 1)[0]]
        sents = [s for s in re.split(r'(?<=[۔؟!])\s+', top) if s.strip()] or [top]
        qw = set(words(q))
        pred = max(sents, key=lambda s: len(qw & set(words(s))))
        rows.append({'q': q, 'gold': a, 'pred': pred, **score(pred, a)})
    s = summarize(rows)
    print(f"[retrieval_only] EM {s['em']:.3f} | word F1 {s['word_f1']:.3f} | char F1 {s['char_f1']:.3f}")
    with open(os.path.join(OUT, 'retrieval_only_test_predictions.jsonl'), 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    log_row('retrieval_only', '0', s, len(rows), 'BM25 top-1 passage, best-overlap sentence')
    raise SystemExit


class Cfg:
    pass


if args.mode in ('check_gen', 'demo'):
    # batched decoding must give the same answers as one-by-one decoding (40 dev questions)
    sd = torch.load(os.path.join(ROOT, args.ckpt), map_location=device)
    cfg = Cfg()
    for k_, v_ in sd['cfg'].items():
        setattr(cfg, k_, v_)
    cfg.dropout = 0.0
    model = GPT(cfg).to(device)
    model.load_state_dict(sd['model'])
    if sd.get('copy') is not None:
        COPY = CopyHead(cfg.n_embd, len(chars)).to(device)
        COPY.load_state_dict(sd['copy'])
    k = sd['args']['k']
    if args.mode == 'demo':
        gold = dict(test_pairs)
        qs = args.ask or [test_pairs[i][0] for i in (5, 120)]
        for q in qs:
            print('=' * 70)
            print('QUESTION:', q)
            for n_, i in enumerate(bm25(q, k), 1):
                print(f'BOOK PASSAGE {n_} (BM25):', passages[i][:300])
            print('MODEL ANSWER:', generate(model, prompt_for(q, k), cfg.block_size))
            if q in gold:
                print('CORRECT ANSWER:', gold[q])
        raise SystemExit
    prompts = [prompt_for(q, k) if k else f'سوال: {q}\nجواب: ' for q, _ in dev_pairs[:40]]
    t0 = time.time(); seq = [generate(model, p_, cfg.block_size) for p_ in prompts]; t_seq = time.time() - t0
    t0 = time.time(); bat = generate_batch(model, prompts, cfg.block_size); t_bat = time.time() - t0
    same = sum(a_ == b_ for a_, b_ in zip(seq, bat))
    print(f'identical answers: {same}/40 | one-by-one {t_seq:.1f}s | batched {t_bat:.1f}s')
    for a_, b_ in zip(seq, bat):
        if a_ != b_:
            print('SEQ:', a_[:120]); print('BAT:', b_[:120]); break
    raise SystemExit


if args.mode == 'eval_legacy':
    # the old fine-tuned model from finetune_qa_v2.ipynb: 10.8M, learned positions, LayerNorm, context 256, no retrieval
    cfg = Cfg()
    for k_, v_ in dict(n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.0, act='relu', mlp_hidden=0,
                       norm='layernorm', pos='learned', tie=0, init='normal', arch='gpt', vocab_size=len(chars)).items():
        setattr(cfg, k_, v_)
    model = GPT(cfg).to(device)
    sd = torch.load(os.path.join(ROOT, 'checkpoints/gpt_urdu_qa_v2.pt'), map_location=device)
    model.load_state_dict(legacy_to_new(sd, 6, 6))
    params = sum(p_.numel() for p_ in model.parameters())
    s, n = run_test(model, 0, 256, 'legacy_qa_v2')
    log_row('legacy_qa_v2', f'{params / 1e6:.2f}M', s, n, 'checkpoints/gpt_urdu_qa_v2.pt, no retrieval')
    raise SystemExit

# --- train ---
assert args.run, '--run is required for training'
torch.manual_seed(args.seed)
init = torch.load(os.path.join(ROOT, args.init_ckpt), map_location=device)
a0 = init['args']
cfg = Cfg()
# train.py defaults, for checkpoints saved before a flag existed (e.g. r00_baseline.pt)
DEFAULTS = {'act': 'relu', 'mlp_hidden': 0, 'norm': 'layernorm', 'pos': 'learned', 'tie': 0, 'init': 'normal',
            'arch': 'gpt', 'n_unique': 2, 'loops': 3, 'levels': 2, 'hg_tied': 1}
for k_ in ('n_layer', 'n_head', 'n_embd', 'act', 'mlp_hidden', 'norm', 'pos', 'tie', 'init', 'arch', 'n_unique', 'loops', 'levels', 'hg_tied'):
    setattr(cfg, k_, a0.get(k_, DEFAULTS.get(k_)))
cfg.block_size, cfg.dropout, cfg.vocab_size = args.block_size, args.dropout, len(chars)
assert cfg.pos == 'rope' or args.block_size <= a0['block_size'], 'longer context than pretraining needs RoPE'
model = GPT(cfg).to(device)
model.load_state_dict(init['model'])
params = sum(p_.numel() for p_ in model.parameters())
if args.copy:
    assert cfg.arch == 'gpt'
    COPY = CopyHead(cfg.n_embd, len(chars)).to(device)
    params += sum(p_.numel() for p_ in COPY.parameters())
    # causality check: changing input position t must not change log-probs before t
    with torch.no_grad():
        model.eval()
        x = torch.randint(len(chars), (2, 300), device=device)
        base = logp(model, x)
        worst = 0.0
        for t in (5, 100, 299):
            x2 = x.clone()
            x2[:, t] = (x2[:, t] + 1) % len(chars)
            worst = max(worst, (logp(model, x2)[:, :t] - base[:, :t]).abs().max().item())
        model.train()
    print(f'copy head leak test: max change before perturbed position {worst:.2e} ({"OK" if worst < 1e-3 else "LEAK"})')
    assert worst < 1e-3

tr = make_examples(train_pairs, args.k, random.Random(args.seed) if args.train_oracle else None)
dv = make_examples(dev_pairs, args.k)  # dev always uses plain BM25, like test
print(f'run {args.run} | k={args.k} | params {params:,} | max sample len {max(len(x) for x, _ in tr)}')
trainable = list(model.parameters()) + (list(COPY.parameters()) if COPY is not None else [])
opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
rng = random.Random(args.seed)
ckpt = os.path.join(EXP, 'checkpoints', f'{args.run}.pt')
best, best_step, step, t0 = float('inf'), 0, 0, time.time()
done = False
while not done:
    for X, Y in batches(tr, args.batch_size, True, rng):
        if step % args.eval_interval == 0:
            dl = answer_loss(model, dv)
            flag = ''
            if dl < best:
                best, best_step, flag = dl, step, ' *'
                torch.save({'model': model.state_dict(), 'copy': COPY.state_dict() if COPY is not None else None,
                            'args': vars(args), 'cfg': vars(cfg)}, ckpt)
            print(f'step {step:5d} | dev answer loss {dl:.4f} | {time.time() - t0:5.0f}s{flag}', flush=True)
            if step - best_step >= args.patience * args.eval_interval or step >= args.max_iters:
                done = True
                break
        for g in opt.param_groups:
            g['lr'] = args.lr * min(1.0, (step + 1) / args.warmup)
        loss = loss_on(model, X, Y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        step += 1

best_sd = torch.load(ckpt, map_location=device)
model.load_state_dict(best_sd['model'])
if COPY is not None:
    COPY.load_state_dict(best_sd['copy'])
print(f'best dev answer loss {best:.4f} at step {best_step} | train time {time.time() - t0:.0f}s')
s, n = run_test(model, args.k, args.block_size, args.run)
log_row(args.run, f'{params / 1e6:.2f}M', s, n, f'k={args.k}, dev answer loss {best:.4f} @ step {best_step}')
