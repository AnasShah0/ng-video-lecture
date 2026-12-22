# Research notes: looking for a new core mechanism (2026-10-11)

Four literature surveys were run with web search (attention mechanisms, data-efficient small LMs, Arabic-script/Urdu
character models, memory and retrieval architectures). **The arXiv IDs below come from those surveys. Open and read
each paper before citing it**, especially the 2026 preprints.

## What our own runs say (from RESULTS.md)
- The bottleneck is memorization. Val loss bottoms out after about 45–130 passes over 1M training characters.
- A smaller model generalizes better: 2.70M params give 1.4542, against 1.5048 for 10.8M.
- Depth beats width at equal params. RoPE helps; SwiGLU hurts (it fits the training set faster).
- Rough capacity check, our arithmetic: the train set is about 1M chars × about 2.1 bits per char ≈ 2.1M bits.
  Allen-Zhu & Li report about 2 bits of stored knowledge per parameter (2404.05405, measured in a different setting).
  On that estimate a 2.7M model could hold about 5M bits, so it can store the whole book, and memorizing is the cheapest way to lower the loss.

## What the literature says, for our regime
- Almost every new mechanism since 2023 (Diff Transformer 2410.05258, FoX 2503.02130, gated attention 2505.06708,
  Mamba-3 2603.15569, RWKV-7 2503.14456, Titans 2501.00663, ...) was designed and tested at 100M+ params, mostly in one pass over the data.
  No survey found results below 50M params on about 1M characters.
- With repeated data, autoregressive LMs stop gaining after about 16 epochs (Muennighoff 2305.16264). Masked diffusion
  keeps gaining for about 100 epochs, and the authors credit its implicit augmentation over token orderings (2507.15857, 2511.03276).
- "A model overfits with the parameters it stores, not the blocks it executes": looped or weight-tied depth wins on repeated data (2609.19107).
  Looping is biased toward reasoning over memorization (2502.17416). A 7M recursive 2-layer net learns from about 1k puzzles (2510.04871).
- The fixes that work under data limits all sit outside the architecture: about 30× weight decay, ensembles distilled into a student (2509.14786),
  random-token-replacement augmentation (2606.16246), self-distillation, and dropout (2305.13230).
- Retrieval gives small models the performance of larger ones: RETRO 2112.04426, In-Context RALM 2302.00083, TTT-NN 2305.18466,
  LmLm 2505.15962 (a 382M model beats LLaMA2-7B on PopQA), and 2604.00715 (small models gain most). Most of RETRO's gain is copying (2302.12128).
  Nothing found below about 30M params or at character level.
- Urdu/Arabic script:
  - Dotless Arabic (2312.16104) deletes the dots. Korean jamo models compose characters from sub-character embeddings (EACL 2023).
  - No paper found that factorizes letters into rasm (skeleton) + dots inside an LM.
  - No published sub-10M char-level Urdu LM, and no Urdu char-level bits-per-char baselines.
  - The nearest Urdu LM is UrduLM, 100M params (2601.17664).

## Candidate inventions (ranked)
1. **Corpus attention / suffix-match attention.** This is a new core mechanism. An attention layer whose keys are not the
   current context but positions in the whole training corpus whose preceding characters match the current context,
   found exactly through an n-gram or suffix index. The values are the characters that follow those corpus positions.
   During training, matches inside the model's own window are excluded (leave-one-out), so it cannot simply copy itself.
   - Relatives: kNN-LM (post-hoc, over hidden states), Memorizing Transformers (over its own past), RETRO (chunk retrieval, 150M+),
     and Engram / infini-gram (parametric or count-based).
   - Our angle: exact-match retrieval trained end-to-end as an attention layer inside a tiny character-level model.
     It moves "knowledge" out of the weights, and the store can be swapped at test time with new books.
     This connects straight to Phase 5.
2. **Rasm-factorized characters.** The input embedding is E(rasm) + E(dots). The output is a two-stage softmax, P(rasm) · P(dots | rasm).
   Specific to the script and apparently unpublished. Gains should show most on rare letters (ٹ ڈ ڑ ث ظ ژ). Cheap to build.
3. **Stochastic looped depth.** A shared 1–2 block core looped a random number of times per batch, used as a regulariser
   ("dropout over depth"). It fits our depth-beats-width and smaller-is-better results.
   Looping on repeated data has been studied at 100M tokens, but not at about 1M characters with hundreds of epochs.

## Fairness requirement before claiming anything
Any new mechanism must beat a **well-regularized** baseline, not only run 0: tuned dropout and weight decay, a cosine LR schedule,
and random-token-replacement noise. Reviewers will otherwise say the gain is just regularization. This is the Phase 3 sweep.

## Pilot + critical review of corpus attention (2026-10-11)

**Pilot** (`experiments/pilot_ngram.py`). Mix each model's next-char probabilities with an exact-match ("infini-gram") lookup in the
**train** text: p = (1-λ)·p_model + λ·p_lookup, one λ per match-length bucket. λ is fitted on even val windows and scored on odd
windows, then the reverse, so it is never scored on the windows it was fitted on. The store holds the train split only.

| model (checkpoint) | params | val loss alone | val loss with lookup | gain (nats) |
|---|---|---|---|---|
| r00_baseline | 10.82M | 1.5061 | 1.4670 | -0.039 |
| ckpt_L6_C192_s1337 (RoPE+RMSNorm) | 2.70M | 1.4490 | 1.4260 | -0.023 |
| ckpt_L4_C128_s1337 (RoPE+RMSNorm) | 0.82M | 1.4824 | 1.4490 | -0.033 |

The two ckpt_* runs repeat r10_new_L6_C192_s1337 (1.4549) and r10_new_L4_C128_s1337 (1.4842) to save weights.
Identical settings gave slightly different numbers, because GPU kernels are not deterministic.

- The book holds information the models have not absorbed. The gain is largest for the worst-fitting model (10.8M, overfit)
  and smallest for the best one (2.7M).
- 0.82M + lookup = 1.4490, the same as the 2.7M model alone (3.3x fewer params).
- Match lengths: 87% of val positions have their longest train match at 4–15 chars, and only 1.6% at 16 or more. So this is mostly
  word-level n-gram smoothing, not copying of near-duplicate passages.

**Review (Fable agent, web search).** Novelty is **incremental, not new**:
- RWKV "ROSA" (arXiv 2602.02499, as reported by the agent; verify before citing) already injects the continuation of the longest
  suffix match as a learned embedding. It searches its own context, not a corpus.
- infini-gram (2401.17377) is exactly the interpolation used in the pilot.
- REST (2311.08252) and SAM-Decoding (2411.10666) use suffix arrays over a datastore.
- Char-level retrieval gains have historically been small (SPALM on enwik8, about 0.01 bpc).

The agent also notes that exact matching cannot help paraphrased QA answers. A learned layer would have to beat the pilot's
interpolation, with λ tuned on a separate split, and after the Phase 3 regularization sweep (which may shrink the gain).

**Conclusion.** The idea is sound as "a tiny model plus a book lookup matches a bigger model" (a modest, honest result).
It is not a new core mechanism on the level of self-attention.

## Invention search, round 2 (2026-10-11): 5 idea-generation agents, 15 ideas, 6 shortlisted for review
The agents labelled every idea themselves ("likely new" / "partially new"). None claimed self-attention-level novelty.

| # | idea | area | agent label | core mechanism in one line |
|---|---|---|---|---|
| 1 | Location adversary | objective | likely new | gradient-reversal adversary predicts which corpus chunk a hidden state came from; the trunk learns to hide location, the code that memorization needs |
| 2 | Fading-Precision Attention | architecture | partially new | at train time, values read from distance d get noise whose variance grows with d beyond an exact buffer w; caps the far-context bits that memorization needs |
| 3 | Curvature-Tail Decay | optimization | partially new | weight decay applied only to low-curvature K-FAC eigencomponents (where 2510.24256 locates memorization), continuously during training |
| 4 | Splice replay | augmentation (hippocampal replay) | partially / likely new | cut training windows at exact k-gram matches and continue from another corpus position, with k drawn from the val novelty profile |
| 5 | Loop-Rotary Conjugation | architecture (looped) | likely new, modest | shared looped block reads and writes in a fixed rotated frame per loop (RoPE over depth): distinct per-loop functions with zero stored params |
| 6 | Scale-Tied Hourglass | architecture | partially new | one shared block applied at character, 2x-pooled and 4x-pooled resolutions (a renormalization-style prior) |

Not shortlisted: out-of-fold distillation (exists: cross-fitting 2104.09732), pseudo-word renaming, Two-Clock RoPE (~HiRoPE),
Eigen-SNR SOAP, Fragility-Gated Loss, self-backoff prior, TD successor head, Snap-Loop, ternary bit-budget.

### Fable reviews of the 6 shortlisted ideas (2026-10-11)
| # | idea | novelty verdict | P(≥0.01 nats over tuned baseline) | key reason |
|---|---|---|---|---|
| 1 | Location adversary | exists in substance: Privacy Regularization, NAACL 2021 (2103.07567), author-ID adversary | low (~15%) | char-level memorization is n-gram tables, not a location code; chunk ID ≈ topic, which val needs |
| 2 | Fading-Precision Attention | partially new: the stochastic, distance-growing value noise is new; the buffer + fade structure is from fleeting memory (2508.05803) | low-medium (~25%) | must beat the deterministic fleeting-memory mask; info leaks via multi-hop exact chains (a bias, not a cap) |
| 3 | Curvature-Tail Decay | new mechanism, old principle (generalized ridge in the curvature basis) | low (~20%) | isotropic weight decay already shrinks low-curvature directions; the tail also holds real rare structure |
| 4 | Splice replay | core exists: "Dissociated Press" mixed-order Markov resampling; GECA, RecombiText | low (~15–20%) | label noise pushes toward a k-order predictor; at useful rates long keys survive |
| 5 | Loop-Rotary Conjugation | partially new, but the goal (distinct loops at zero params) is already met by Universal Transformer's timestep sinusoid | low (<15%) vs a looped baseline | likely collapses to plain looping through low-frequency channels |
| 6 | Scale-Tied Hourglass | partially new for LMs; vision precedent SRN-DeblurNet (1802.01770) shares one net across scales | low-medium (~30%); ~40% vs an equal-param flat looped model | testable claim: "tying across scales regularizes" |

Reviewers' consensus: none is self-attention-level. Best two to test: **#6 Scale-Tied Hourglass** and **#2 FPA**.
Mandatory controls: a well-regularized baseline (dropout/WD sweep, cosine LR, token-replacement noise), a flat looped model at equal stored params (for #6),
and a local-window / fleeting-memory mask (for #2).

## Copy-mechanism improvement plan (research agent, 2026-10-11), ranked by gain per hour; choose on dev F1, score test once
1. LM-scored extraction / hybrid: score candidate sentences and clauses of the top-k passages by the length-normalized log p(candidate | prompt). No training.
2. Decoding fixes: no repeated word 3-grams, mask self-copy from answer positions, hard pointer continuation, beam 4 + length penalty,
   context-aware decoding p(y|c,x)^(1+α)/p(y|x)^α (Shi 2023, 2305.14739).
3. Retrieval: sentence chunks of 100–150 chars with k=6–8, self-LM reranking (UPR, 2204.07496), and an answer-bank probe on dev.
4. Trained soft pointer continuation + LCS alignment supervision of the copy attention + gate supervision (Gulcehre 2016, Gehrmann 2018).
5. Synthetic cloze-retrieval reading tasks from the books + a short induction warm-up, then 50/50 with real QA data.
Evidence that this scale can work: BiDAF (2.6M params) reaches 77.3 SQuAD F1 with extractive pointers (1611.01603).
