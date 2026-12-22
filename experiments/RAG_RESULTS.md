# Phase 5: retrieval Q&A results

Rows appended by `experiments/rag.py`. Test = data/urdu_qa_val.txt (886 pairs, never seen in any wording), greedy decoding, one answer line. Scores on normalized text (diacritics and punctuation removed): EM = exact match, word F1 / char F1 = bag-of-words / bag-of-chars overlap between prediction and gold answer. Predictions in `experiments/rag/<run>_test_predictions.jsonl`.

| run | params | test q | EM | word F1 | char F1 | details | what it is |
|---|---|---|---|---|---|---|---|
| retrieval_only | 0 | 886 | 0.000 | 0.283 | 0.621 | BM25 top-1 passage, best-overlap sentence | no model: BM25 top-1 passage, sentence with most question words |
| legacy_qa_v2 | 10.82M | 886 | 0.000 | 0.180 | 0.584 | checkpoints/gpt_urdu_qa_v2.pt, no retrieval | OLD model gpt_urdu_qa_v2.pt (10.8M), no retrieval |
| q00_noret | 2.70M | 886 | 0.000 | 0.127 | 0.486 | k=0, dev answer loss 1.2153 @ step 500 | 2.7M pretrained model fine-tuned on Q&A, NO passages (control) |
| q01_rag_k2 | 2.70M | 886 | 0.000 | 0.136 | 0.543 | k=2, dev answer loss 1.2322 @ step 500 | 2.7M pretrained model fine-tuned with 2 BM25 passages |
| q03_rag_k2_oracle | 2.70M | 886 | 0.000 | 0.118 | 0.517 | k=2, dev answer loss 1.2374 @ step 500 | 2.7M + 2 BM25 passages; TRAINING passages always include the answer-matching passage (test uses plain BM25) |
| q04_rag_k2_oracle_ctx1024 | 2.70M | 886 | 0.000 | 0.116 | 0.516 | k=2, dev answer loss 1.2227 @ step 500 | q03 recipe, but starting from the model re-pretrained at context 1024 (r14) |
| q05_rag_k2_oracle_ctx1024_copy | 2.73M | 886 | 0.002 | 0.276 | 0.637 | k=2, dev answer loss 1.1730 @ step 500 | q04 + pointer/copy head (CopyHead): model can copy characters from the passages |

## Re-scored with robust metrics (`python experiments/rag_score.py`), test = 886 questions
Primary metric = **answer-word F1**: word F1 after removing the question's words from both prediction and gold, so echoing the question
scores 0. Bag-of-chars F1 (the "char F1" column above) is not meaningful in Urdu: a random wrong answer scores ~0.63.

| run | what it is | answer-word F1 | LCS char F1 |
|---|---|---|---|
| floor: random other answer | | 0.092 | 0.343 |
| floor: echo the question | | 0.000 | 0.433 |
| legacy_qa_v2 | old 10.8M checkpoint, no retrieval (its early stopping used this test set, so it is optimistic) | 0.114 | 0.383 |
| q00_noret | 2.7M, no passages | 0.096 | 0.336 |
| q01_rag_k2 | 2.7M + 2 BM25 passages | 0.109 | 0.346 |
| q03_rag_k2_oracle | + an answer-matched passage in TRAINING only | 0.096 | 0.334 |
| q04_rag_k2_oracle_ctx1024 | + model re-pretrained at context 1024 (r14) | 0.095 | 0.333 |
| **q05_rag_k2_oracle_ctx1024_copy** | **+ pointer/copy head** | **0.165** | 0.425 |
| retrieval_only | no model: best-overlap sentence of the BM25 top-1 passage | **0.202** | 0.401 |

Diagnosis notes:
- The ctx-256 pretrained model scores val loss 2.87 on 1024-char windows (1.45 at 256), so RoPE did not extrapolate. r14 fixed it (1.43 at 1024).
- BM25(question) top-2 covers ≥50% of answer words for only ~53% of train questions; an answer-matched oracle passage covers 94%.
- Only the copy head moved dev answer loss below the no-retrieval control (1.173 vs 1.215). On test it is the first model clearly above
  the floors and the old model (0.165), but still below the extractive no-model baseline (0.202). Its predictions show repetition loops.
- From here on, test decoding is batched (left padding + attention mask). On 40 dev questions, 37/40 answers for q05 were identical to
  one-by-one decoding, and the rest differed by bf16 rounding (e.g. معنی vs معنے).
