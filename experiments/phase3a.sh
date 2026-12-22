#!/usr/bin/env bash
# Phase 3a: regularization / schedule sweep on the Phase 2 best model (6L/192d/3H, RoPE+RMSNorm, 2.70M params).
# Reference = r10_new_L6_C192 (seeds 1337, 2; constant LR 3e-4, dropout 0.2, wd 0.01): mean best val 1.4542.
# One change per group, same 2 seeds. This builds the "well-regularized baseline" any new idea must beat.
cd "$(dirname "$0")/.." || exit 1
export PYTHONIOENCODING=utf-8
BASE="--pos rope --norm rmsnorm --n_layer 6 --n_embd 192 --n_head 3 --save_ckpt 0"
ES="--max_iters 20000 --patience 6"
group () {  # id, flags, note
  for seed in 1337 2; do
    run="$1_s${seed}"
    python experiments/train.py --run "$run" --seed $seed $BASE $2 --note "$3 (seed $seed)" > "experiments/logs/$run.log" 2>&1
    echo "$run: $(tail -n 1 experiments/logs/$run.log)"
  done
}
group r12_cosine   "--schedule cosine --warmup 200 --max_iters 10000"  "2.7M + cosine LR (warmup 200, 10k steps, floor 0.1x)"
group r12_drop01   "--dropout 0.1 $ES"                                  "2.7M, dropout 0.2 -> 0.1"
group r12_drop03   "--dropout 0.3 $ES"                                  "2.7M, dropout 0.2 -> 0.3"
group r12_wd01     "--weight_decay 0.1 $ES"                             "2.7M, weight decay 0.01 -> 0.1"
group r12_wd03     "--weight_decay 0.3 $ES"                             "2.7M, weight decay 0.01 -> 0.3"
group r12_noise05  "--input_noise 0.05 $ES"                             "2.7M + 5% random input-char replacement"
group r12_noise10  "--input_noise 0.10 $ES"                             "2.7M + 10% random input-char replacement"
echo PHASE3A_DONE
