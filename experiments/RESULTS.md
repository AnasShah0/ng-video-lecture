# Experiment results

Rows are appended automatically by `experiments/train.py` at the end of each run; full config and loss curve in `experiments/runs/<run>.json`, console logs in `experiments/logs/`.

**Fixed eval protocol.** Split on characters: first 90% of `urdu_books_pretrain.txt` train, last 10% val (111,559 chars).
Val loss = mean cross-entropy over the whole val set in 435 non-overlapping 256-token windows (deterministic).
Bits per char (bpc) = total val nats / val chars / ln 2. Train loss = same on 435 fixed seeded train windows.
Eval every 250 steps; "best" = lowest val loss seen. All runs bf16 autocast on an RTX 3090.

**Phase 1 notes (from actual runs).**
- Code check: the original `checkpoints/gpt_urdu.pt` (step 5000), loaded read-only into `train.py`'s model and scored with this protocol: train 0.9817, val 1.5508, bpc 2.2374, against 1.5505 for r00 at step 5000.
- Seed noise (r00 with seeds 1337/2/3): best val 1.5048 ± 0.0049 (range 0.0095), bpc 2.1709 ± 0.0071.
  A single-seed change smaller than about **0.01** in val loss is within noise.

| run | params | tokens seen (at best / total) | train time | best val loss (step) | val bpc | train loss @best | final val | what changed |
|---|---|---|---|---|---|---|---|---|
| r00_baseline | 10.82M | 57.3M / 81.9M | 3.5 min | 1.5061 (3500) | 2.1729 | 1.1745 | 1.5505 | baseline: gpt_urdu.ipynb settings (6L/6H/384d, ctx 256, dropout 0.2, AdamW 3e-4 wd 0.01, 5000 steps, seed 1337) |
| r00_seed2 | 10.82M | 61.4M / 81.9M | 3.5 min | 1.4993 (3750) | 2.1631 | 1.1445 | 1.5475 | noise check: run 0 with seed 2 |
| r00_seed3 | 10.82M | 53.2M / 81.9M | 3.5 min | 1.5088 (3250) | 2.1768 | 1.2139 | 1.5572 | noise check: run 0 with seed 3 |
| r01_gelu_s1337 | 10.82M | 53.2M / 77.8M | 3.4 min | 1.5047 (3250) | 2.1708 | 1.1812 | 1.5685 | ReLU -> GELU (seed 1337) |
| r01_gelu_s2 | 10.82M | 45.1M / 69.6M | 3.1 min | 1.5097 (2750) | 2.1780 | 1.2689 | 1.5353 | ReLU -> GELU (seed 2) |
| r01_gelu_s3 | 10.82M | 45.1M / 69.6M | 3.1 min | 1.5075 (2750) | 2.1748 | 1.2853 | 1.5350 | ReLU -> GELU (seed 3) |
| r02_rmsnorm_s1337 | 10.81M | 61.4M / 86.0M | 3.7 min | 1.4997 (3750) | 2.1636 | 1.1453 | 1.5717 | LayerNorm -> RMSNorm (seed 1337) |
| r02_rmsnorm_s2 | 10.81M | 45.1M / 69.6M | 3.0 min | 1.4979 (2750) | 2.1611 | 1.2849 | 1.5154 | LayerNorm -> RMSNorm (seed 2) |
| r02_rmsnorm_s3 | 10.81M | 61.4M / 86.0M | 3.7 min | 1.5027 (3750) | 2.1679 | 1.1552 | 1.5571 | LayerNorm -> RMSNorm (seed 3) |
| r03_tie_s1337 | 10.78M | 49.2M / 73.7M | 3.2 min | 1.5074 (3000) | 2.1748 | 1.2385 | 1.5386 | tie token embedding and output weights (seed 1337) |
| r03_tie_s2 | 10.78M | 53.2M / 77.8M | 3.4 min | 1.5019 (3250) | 2.1667 | 1.2066 | 1.5575 | tie token embedding and output weights (seed 2) |
| r03_tie_s3 | 10.78M | 57.3M / 81.9M | 3.8 min | 1.5069 (3500) | 2.1740 | 1.1733 | 1.5446 | tie token embedding and output weights (seed 3) |
| r04_rope_s1337 | 10.72M | 41.0M / 65.5M | 3.9 min | 1.4934 (2500) | 2.1545 | 1.2232 | 1.5342 | learned positions -> RoPE (seed 1337) |
| r04_rope_s2 | 10.72M | 45.1M / 69.6M | 4.1 min | 1.4858 (2750) | 2.1436 | 1.1945 | 1.5259 | learned positions -> RoPE (seed 2) |
| r04_rope_s3 | 10.72M | 36.9M / 61.4M | 3.2 min | 1.4877 (2250) | 2.1463 | 1.2737 | 1.5145 | learned positions -> RoPE (seed 3) |
| r05_swiglu_s1337 | 10.82M | 32.8M / 57.3M | 2.7 min | 1.5211 (2000) | 2.1945 | 1.2806 | 1.5973 | ReLU MLP -> SwiGLU (hidden 1024, same params) (seed 1337) |
| r05_swiglu_s2 | 10.82M | 36.9M / 61.4M | 2.8 min | 1.5168 (2250) | 2.1882 | 1.2370 | 1.6095 | ReLU MLP -> SwiGLU (hidden 1024, same params) (seed 2) |
| r05_swiglu_s3 | 10.82M | 32.8M / 57.3M | 2.7 min | 1.5043 (2000) | 2.1703 | 1.2701 | 1.5869 | ReLU MLP -> SwiGLU (hidden 1024, same params) (seed 3) |
| r06_init_s1337 | 10.82M | 45.1M / 69.6M | 2.9 min | 1.4953 (2750) | 2.1573 | 1.1951 | 1.5658 | nanoGPT init: residual proj std 0.02/sqrt(2*n_layer) (seed 1337) |
| r06_init_s2 | 10.82M | 36.9M / 61.4M | 2.6 min | 1.5017 (2250) | 2.1665 | 1.2708 | 1.5382 | nanoGPT init: residual proj std 0.02/sqrt(2*n_layer) (seed 2) |
| r06_init_s3 | 10.82M | 41.0M / 65.5M | 2.9 min | 1.4994 (2500) | 2.1631 | 1.2415 | 1.5492 | nanoGPT init: residual proj std 0.02/sqrt(2*n_layer) (seed 3) |

### Phase 2a summary: one change at a time, mean of 3 seeds (1337/2/3), reference = r00 (3 seeds)
Generated with `python experiments/summarize.py --ref r00_baseline,r00_seed2,r00_seed3 --groups r01_gelu r02_rmsnorm r03_tie r04_rope r05_swiglu r06_init`.
Runs used `--max_iters 10000 --patience 6`; constant LR, so early stopping only ends a run 1500 steps after its best.

| group | seeds | params | best val (mean ± sd) | min–max | Δ vs ref | val bpc | best step | train time |
|---|---|---|---|---|---|---|---|---|
| reference (r00) | 3 | 10.82M | 1.5048 ± 0.0049 | 1.4993–1.5088 | +0.0000 | 2.1709 | 3500 | 3.5 min |
| r01_gelu | 3 | 10.82M | 1.5073 ± 0.0025 | 1.5047–1.5097 | +0.0025 | 2.1746 | 2917 | 3.2 min |
| r02_rmsnorm | 3 | 10.81M | 1.5001 ± 0.0024 | 1.4979–1.5027 | -0.0046 | 2.1642 | 3417 | 3.5 min |
| r03_tie | 3 | 10.78M | 1.5054 ± 0.0031 | 1.5019–1.5074 | +0.0007 | 2.1718 | 3250 | 3.4 min |
| r04_rope | 3 | 10.72M | 1.4890 ± 0.0039 | 1.4858–1.4934 | -0.0158 | 2.1482 | 2500 | 3.8 min |
| r05_swiglu | 3 | 10.82M | 1.5141 ± 0.0087 | 1.5043–1.5211 | +0.0093 | 2.1843 | 2083 | 2.7 min |
| r06_init | 3 | 10.82M | 1.4988 ± 0.0032 | 1.4953–1.5017 | -0.0060 | 2.1623 | 2500 | 2.8 min |

Verdict: RoPE is a clear win (all 3 seeds beat the best baseline seed). RMSNorm and nanoGPT init are small but consistent
(every seed below the baseline mean). GELU and tying are neutral; tying is kept because it removes params at no cost.
SwiGLU hurts: it fits train faster and overfits earlier (best step ~2100). Next: add winners cumulatively on top of RoPE.
| r07_rope_rms_s1337 | 10.71M | 41.0M / 65.5M | 3.4 min | 1.4844 (2500) | 2.1416 | 1.2224 | 1.5307 | r04 + RMSNorm (seed 1337) |
| r07_rope_rms_s2 | 10.71M | 49.2M / 73.7M | 4.0 min | 1.4854 (3000) | 2.1429 | 1.1599 | 1.5389 | r04 + RMSNorm (seed 2) |
| r07_rope_rms_s3 | 10.71M | 45.1M / 69.6M | 3.7 min | 1.4882 (2750) | 2.1470 | 1.2014 | 1.5351 | r04 + RMSNorm (seed 3) |
| r08_rope_rms_init_s1337 | 10.71M | 32.8M / 57.3M | 2.9 min | 1.4938 (2000) | 2.1551 | 1.2260 | 1.5356 | r07 + nanoGPT init (seed 1337) |
| r08_rope_rms_init_s2 | 10.71M | 36.9M / 61.4M | 3.4 min | 1.4794 (2250) | 2.1343 | 1.1744 | 1.5567 | r07 + nanoGPT init (seed 2) |

### Phase 2b summary: stacking winners on top of RoPE
Generated with `python experiments/summarize.py --ref r00_baseline,r00_seed2,r00_seed3 --groups r04_rope r07_rope_rms r08_rope_rms_init`.

| group | seeds | params | best val (mean ± sd) | min–max | Δ vs ref | val bpc | best step | train time |
|---|---|---|---|---|---|---|---|---|
| reference (r00) | 3 | 10.82M | 1.5048 ± 0.0049 | 1.4993–1.5088 | +0.0000 | 2.1709 | 3500 | 3.5 min |
| r04_rope | 3 | 10.72M | 1.4890 ± 0.0039 | 1.4858–1.4934 | -0.0158 | 2.1482 | 2500 | 3.8 min |
| r07_rope_rms | 3 | 10.71M | 1.4860 ± 0.0019 | 1.4844–1.4882 | -0.0188 | 2.1438 | 2750 | 3.7 min |
| r08_rope_rms_init | 2 | 10.71M | 1.4866 ± 0.0102 | 1.4794–1.4938 | -0.0182 | 2.1447 | 2125 | 3.2 min |

Stopped early by decision: r08 seed 3 was killed at step 0 (no row) and r09 (+ tying) was not run. Reasons:
init adds nothing on top of RoPE+RMSNorm (mean 1.4866 vs 1.4860, seeds disagree: +0.009 / -0.006), and tying was
neutral alone and saves only 39k params (0.4%). **Chosen Phase 2 config: `--pos rope --norm rmsnorm` (r07).**
| r09_combo_s1337 | 10.67M | 28.7M / 53.2M | 2.7 min | 1.4863 (1750) | 2.1443 | 1.2818 | 1.5153 | r08 + weight tying (seed 1337) |
| r09_combo_s2 | 10.67M | 36.9M / 61.4M | 3.9 min | 1.4776 (2250) | 2.1317 | 1.1767 | 1.5413 | r08 + weight tying (seed 2) |
| r10_new_L6_C256_s1337 | 4.78M | 65.5M / 90.1M | 10.3 min | 1.4670 (4000) | 2.1165 | 1.2260 | 1.4770 | shrink: RoPE+RMSNorm at 6L/256d/4H (seed 1337) |
| r09_combo_s3 | 10.67M | 32.8M / 57.3M | 11.4 min | 1.4819 (2000) | 2.1379 | 1.2257 | 1.5305 | r08 + weight tying (seed 3) |
| r10_new_L4_C256_s1337 | 3.21M | 94.2M / 118.8M | 4.0 min | 1.4729 (5750) | 2.1249 | 1.2264 | 1.4737 | shrink: RoPE+RMSNorm at 4L/256d/4H (seed 1337) |
| r10_new_L6_C192_s1337 | 2.70M | 131.1M / 155.6M | 5.0 min | 1.4549 (8000) | 2.0990 | 1.1757 | 1.4694 | shrink: RoPE+RMSNorm at 6L/192d/3H (seed 1337) |
| r10_new_L4_C192_s1337 | 1.82M | 143.4M / 167.9M | 3.8 min | 1.4652 (8750) | 2.1138 | 1.2691 | 1.4742 | shrink: RoPE+RMSNorm at 4L/192d/3H (seed 1337) |
| r10_new_L6_C128_s1337 | 1.21M | 159.7M / 184.3M | 5.6 min | 1.4677 (9750) | 2.1175 | 1.3060 | 1.4683 | shrink: RoPE+RMSNorm at 6L/128d/2H (seed 1337) |
| r10_new_L4_C128_s1337 | 0.82M | 200.7M / 225.3M | 4.7 min | 1.4842 (12250) | 2.1412 | 1.3669 | 1.4907 | shrink: RoPE+RMSNorm at 4L/128d/2H (seed 1337) |
| r11_base_L6_C256_s1337 | 4.85M | 90.1M / 114.7M | 2.8 min | 1.4834 (5500) | 2.1401 | 1.1899 | 1.5018 | shrink: baseline arch at 6L/256d/4H (seed 1337) |
| r11_base_L4_C256_s1337 | 3.27M | 143.4M / 167.9M | 3.0 min | 1.4856 (8750) | 2.1433 | 1.1814 | 1.4957 | shrink: baseline arch at 4L/256d/4H (seed 1337) |
| r11_base_L6_C192_s1337 | 2.75M | 122.9M / 147.5M | 3.6 min | 1.4857 (7500) | 2.1435 | 1.2581 | 1.4941 | shrink: baseline arch at 6L/192d/3H (seed 1337) |
| r11_base_L4_C192_s1337 | 1.87M | 200.7M / 225.3M | 4.1 min | 1.4838 (12250) | 2.1407 | 1.2544 | 1.4865 | shrink: baseline arch at 4L/192d/3H (seed 1337) |
| r11_base_L6_C128_s1337 | 1.25M | 266.2M / 290.8M | 6.8 min | 1.4762 (16250) | 2.1296 | 1.2992 | 1.4809 | shrink: baseline arch at 6L/128d/2H (seed 1337) |
| r11_base_L4_C128_s1337 | 0.85M | 245.8M / 270.3M | 4.5 min | 1.5006 (15000) | 2.1649 | 1.3936 | 1.5047 | shrink: baseline arch at 4L/128d/2H (seed 1337) |
| r10_new_L6_C256_s2 | 4.78M | 94.2M / 118.8M | 3.6 min | 1.4726 (5750) | 2.1245 | 1.1046 | 1.5084 | shrink: RoPE+RMSNorm at 6L/256d/4H (seed 2) |
| r10_new_L4_C256_s2 | 3.21M | 98.3M / 122.9M | 2.6 min | 1.4691 (6000) | 2.1195 | 1.2104 | 1.4842 | shrink: RoPE+RMSNorm at 4L/256d/4H (seed 2) |
| r10_new_L6_C192_s2 | 2.70M | 114.7M / 139.3M | 4.1 min | 1.4534 (7000) | 2.0968 | 1.2074 | 1.4613 | shrink: RoPE+RMSNorm at 6L/192d/3H (seed 2) |
| r10_new_L4_C192_s2 | 1.82M | 131.1M / 155.6M | 3.3 min | 1.4659 (8000) | 2.1149 | 1.2688 | 1.4700 | shrink: RoPE+RMSNorm at 4L/192d/3H (seed 2) |
| r10_new_L6_C128_s2 | 1.21M | 131.1M / 155.6M | 4.4 min | 1.4780 (8000) | 2.1323 | 1.3453 | 1.4790 | shrink: RoPE+RMSNorm at 6L/128d/2H (seed 2) |
| r10_new_L4_C128_s2 | 0.82M | 217.1M / 241.7M | 4.8 min | 1.4873 (13250) | 2.1457 | 1.3552 | 1.4892 | shrink: RoPE+RMSNorm at 4L/128d/2H (seed 2) |

### Phase 2c summary: shrinking (head size 64, everything else as run 0; `--max_iters 20000 --patience 6`)
Mean best val over seeds (RoPE+RMSNorm: seeds 1337 and 2; baseline arch: seed 1337 only). Full-size rows are r00 (3 seeds) and r07 (3 seeds).
Plot: `experiments/plots/phase2_val_vs_params.png` (`python experiments/plot_params.py --out ...`).

| layers / width / heads | baseline arch: params | best val | RoPE+RMSNorm: params | best val (seeds) | val bpc | best step | tokens at best |
|---|---|---|---|---|---|---|---|
| 6 / 384 / 6 | 10.82M | 1.5048 | 10.71M | 1.4860 | 2.1438 | ~2750 | ~45M |
| 6 / 256 / 4 | 4.85M | 1.4834 | 4.78M | 1.4698 (1.4670, 1.4726) | 2.1205 | 4000–5750 | 66–94M |
| 4 / 256 / 4 | 3.27M | 1.4856 | 3.21M | 1.4710 (1.4729, 1.4691) | 2.1222 | 5750–6000 | 94–98M |
| **6 / 192 / 3** | 2.75M | 1.4857 | **2.70M** | **1.4542** (1.4549, 1.4534) | **2.0979** | 7000–8000 | 115–131M |
| 4 / 192 / 3 | 1.87M | 1.4838 | 1.82M | 1.4656 (1.4652, 1.4659) | 2.1144 | 8000–8750 | 131–143M |
| 6 / 128 / 2 | 1.25M | 1.4762 | 1.21M | 1.4729 (1.4677, 1.4780) | 2.1249 | 8000–9750 | 131–160M |
| 4 / 128 / 2 | 0.85M | 1.5006 | 0.82M | 1.4857 (1.4842, 1.4873) | 2.1435 | 12250–13250 | 201–217M |

Findings:
- Every smaller RoPE+RMSNorm model beats run 0. The smallest tested (0.82M, 13x fewer params) still reaches 1.4857 vs 1.5048,
  so the size floor for matching the baseline was not reached in this sweep.
- Best: 6L/192d/3H, 2.70M params, 1.4542 (bpc 2.098), -0.051 vs run 0 with 4x fewer params; both seeds agree within 0.002.
- RoPE+RMSNorm beats the baseline arch at every size (by 0.003 to 0.031).
- At similar params, depth beats width: 6L/192 (2.70M) 1.4542 vs 4L/256 (3.21M) 1.4710.
- Caveats: dropout stays 0.2 at every size, so "smaller is better" holds under the current regularization. Smaller models
  train for more steps (best at 7000+ steps, 115M+ tokens, i.e. 115+ passes over the 1M-char train set), so they use
  fewer params but more passes over the same data. r10_new_L6_C256_s1337 train time (616s) was inflated by GPU sharing.
| r12_cosine_s1337 | 2.70M | 159.7M / 163.8M | 5.6 min | 1.4517 (9750) | 2.0944 | 1.1736 | 1.4532 | 2.7M + cosine LR (warmup 200, 10k steps, floor 0.1x) (seed 1337) |
| r12_cosine_s2 | 2.70M | 155.6M / 163.8M | 5.2 min | 1.4517 (9500) | 2.0944 | 1.1832 | 1.4539 | 2.7M + cosine LR (warmup 200, 10k steps, floor 0.1x) (seed 2) |
| r12_drop01_s1337 | 2.70M | 65.5M / 90.1M | 2.8 min | 1.4788 (4000) | 2.1335 | 1.1897 | 1.5146 | 2.7M, dropout 0.2 -> 0.1 (seed 1337) |
| r12_drop01_s2 | 2.70M | 53.2M / 77.8M | 2.4 min | 1.4801 (3250) | 2.1354 | 1.2527 | 1.4940 | 2.7M, dropout 0.2 -> 0.1 (seed 2) |
| r12_drop03_s1337 | 2.70M | 159.7M / 184.3M | 5.5 min | 1.4514 (9750) | 2.0940 | 1.2485 | 1.4519 | 2.7M, dropout 0.2 -> 0.3 (seed 1337) |
| r12_drop03_s2 | 2.70M | 176.1M / 200.7M | 6.0 min | 1.4469 (10750) | 2.0874 | 1.2330 | 1.4488 | 2.7M, dropout 0.2 -> 0.3 (seed 2) |
| r12_wd01_s1337 | 2.70M | 143.4M / 167.9M | 6.0 min | 1.4546 (8750) | 2.0986 | 1.1533 | 1.4711 | 2.7M, weight decay 0.01 -> 0.1 (seed 1337) |
| r12_wd01_s2 | 2.70M | 110.6M / 135.2M | 5.1 min | 1.4524 (6750) | 2.0954 | 1.2110 | 1.4642 | 2.7M, weight decay 0.01 -> 0.1 (seed 2) |
| r12_wd03_s1337 | 2.70M | 94.2M / 118.8M | 4.6 min | 1.4628 (5750) | 2.1103 | 1.2498 | 1.4636 | 2.7M, weight decay 0.01 -> 0.3 (seed 1337) |
| r12_wd03_s2 | 2.70M | 94.2M / 118.8M | 4.9 min | 1.4560 (5750) | 2.1005 | 1.2486 | 1.4639 | 2.7M, weight decay 0.01 -> 0.3 (seed 2) |
| r12_noise05_s1337 | 2.70M | 184.3M / 208.9M | 10.0 min | 1.4439 (11250) | 2.0831 | 1.1889 | 1.4500 | 2.7M + 5% random input-char replacement (seed 1337) |
| r12_noise05_s2 | 2.70M | 176.1M / 200.7M | 12.0 min | 1.4451 (10750) | 2.0849 | 1.1987 | 1.4501 | 2.7M + 5% random input-char replacement (seed 2) |

### Phase 3a summary: regularization / schedule on the 2.70M model (6L/192d/3H, RoPE+RMSNorm), 2 seeds (1337, 2)
Reference = r10_new_L6_C192 (constant LR 3e-4, dropout 0.2, wd 0.01). `python experiments/summarize.py --ref r10_new_L6_C192_s1337,r10_new_L6_C192_s2 --groups r12_...`

| group | seeds | params | best val (mean ± sd) | min–max | Δ vs ref | val bpc | best step | train time |
|---|---|---|---|---|---|---|---|---|
| reference (r10_new_L6_C192) | 2 | 2.70M | 1.4542 ± 0.0011 | 1.4534–1.4549 | +0.0000 | 2.0979 | 7500 | 4.5 min |
| r12_cosine (warmup 200, 10k steps) | 2 | 2.70M | 1.4517 ± 0.0000 | 1.4517–1.4517 | -0.0025 | 2.0944 | 9625 | 5.4 min |
| r12_drop01 | 2 | 2.70M | 1.4795 ± 0.0009 | 1.4788–1.4801 | +0.0253 | 2.1344 | 3625 | 2.6 min |
| r12_drop03 | 2 | 2.70M | 1.4492 ± 0.0032 | 1.4469–1.4514 | -0.0050 | 2.0907 | 10250 | 5.8 min |
| r12_wd01 | 2 | 2.70M | 1.4535 ± 0.0016 | 1.4524–1.4546 | -0.0006 | 2.0970 | 7750 | 5.6 min |
| r12_wd03 | 2 | 2.70M | 1.4594 ± 0.0048 | 1.4560–1.4628 | +0.0052 | 2.1054 | 5750 | 4.7 min |
| **r12_noise05** (5% random input-char replacement) | 2 | 2.70M | **1.4445 ± 0.0009** | 1.4439–1.4451 | **-0.0097** | **2.0840** | 11000 | 11.0 min* |

- Best single change: 5% random input-char replacement (targets clean), -0.0097, both seeds below both reference seeds.
- Dropout 0.3 slightly helps, dropout 0.1 clearly hurts, and weight decay is neutral or worse. Cosine is neutral (still improving at its last step).
- Stopped by user decision: r12_noise10 (killed at step 7250, best so far 1.4756 at that point; no row) and the combination run was not done.
- *Train times for r12_noise05_s2 and later are inflated: the GPU was shared with the Idea A runs.

### Idea A (scale-tied hourglass): stopped early, no conclusion
`--arch hourglass --n_unique 2 --levels 2 --hg_tied 1` (1.08M params, leak test passed). r13_hg_tied_s1337 was stopped at step 7000
(best val so far 1.5124). At matched steps it tracked between the 0.82M flat model and the 1.21M flat model, e.g. step 4500: 1.5373 vs
1.5466 (0.82M) and 1.5168 (1.21M); step 6000: 1.5204 vs 1.5318 and 1.4996. No sign of a gain beyond its parameter count. Controls
(r13_loop, r13_hg_untied) were not run. Stopped on user request after the interim trend was reported; this is not a completed negative result.
- Note: after the stop, the runner scripts kept going and started r13_hg_tied_s2 and r12_noise10_s2. Both were killed at step 1250
  together with their runner scripts. No results were written for them; their partial logs remain in `experiments/logs/`.
| r14_ctx1024 | 2.70M | 4.1M / 28.7M | 1.8 min | 1.4346 (250) | 2.0697 | 1.1849 | 1.4459 | continue pretraining the 2.7M model (ckpt_L6_C192_s1337, val 1.449 @ctx256) at context 1024, batch 16 (same chars/step); val loss is measured on 1024-char windows, so not comparable to ctx-256 rows |
