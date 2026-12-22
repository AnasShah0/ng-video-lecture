"""
Re-score saved Q&A predictions (experiments/rag/*_test_predictions.jsonl) with metrics that bare letter frequency cannot fool.
Suggested by the independent audit: in Urdu, bag-of-chars F1 gives ~0.63 to a random wrong answer.

  EM            exact match after normalization (diacritics and punctuation removed)
  ans_word_f1   word F1 after removing the QUESTION's words from both prediction and gold, so copying the question earns nothing
                (primary metric)
  lcs_char_f1   order-aware char F1: longest common subsequence / length (precision and recall), spaces removed
Floors printed for reference: a random other test answer, and echoing the question.

  python experiments/rag_score.py
"""
import collections
import glob
import json
import os
import random
import re

EXP = os.path.dirname(os.path.abspath(__file__))
DIACRITICS = re.compile('[ً-ٰٟ]')


def words(s):
    return re.findall(r'\w+', DIACRITICS.sub('', s))


def f1(pred, gold):
    common = collections.Counter(pred) & collections.Counter(gold)
    n = sum(common.values())
    if n == 0:
        return 0.0
    pr, rc = n / len(pred), n / len(gold)
    return 2 * pr * rc / (pr + rc)


def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b):
            cur.append(prev[j] + 1 if ca == cb else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def score(q, pred, gold):
    pw, gw, qw = words(pred), words(gold), set(words(q))
    em = float(' '.join(pw) == ' '.join(gw))
    pa, ga = [w for w in pw if w not in qw], [w for w in gw if w not in qw]
    if not ga:
        ans = float(not pa)
    else:
        ans = f1(pa, ga) if pa else 0.0
    pc, gc = ''.join(pw), ''.join(gw)
    if pc and gc:
        n = lcs(pc, gc)
        lc = 0.0 if n == 0 else 2 * (n / len(pc)) * (n / len(gc)) / (n / len(pc) + n / len(gc))
    else:
        lc = 0.0
    return em, ans, lc


def table_row(name, rows):
    s = [score(r['q'], r['pred'], r['gold']) for r in rows]
    m = [sum(x[i] for x in s) / len(s) for i in range(3)]
    empty = sum(not r['pred'].strip() for r in rows)
    return f'| {name} | {len(rows)} | {m[0]:.3f} | {m[1]:.3f} | {m[2]:.3f} | {empty} |'


files = sorted(glob.glob(os.path.join(EXP, 'rag', '*_test_predictions.jsonl')))
runs = {}
for path in files:
    with open(path, encoding='utf-8') as f:
        runs[os.path.basename(path).replace('_test_predictions.jsonl', '')] = [json.loads(l) for l in f]

print('| run | test q | EM | answer-word F1 (primary) | LCS char F1 | empty answers |')
print('|---|---|---|---|---|---|')
any_run = next(iter(runs.values()))
golds = [r['gold'] for r in any_run]
shuffled = golds[:]
random.Random(0).shuffle(shuffled)
print(table_row('floor: random other answer', [{'q': r['q'], 'gold': r['gold'], 'pred': s} for r, s in zip(any_run, shuffled)]))
print(table_row('floor: echo the question', [{'q': r['q'], 'gold': r['gold'], 'pred': r['q']} for r in any_run]))
for name, rows in runs.items():
    print(table_row(name, rows))
