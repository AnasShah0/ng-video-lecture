#!/usr/bin/env bash
# Phase 2b: stack the Phase 2a winners one at a time on top of RoPE (r04), 3 seeds each.
cd "$(dirname "$0")/.." || exit 1
export PYTHONIOENCODING=utf-8
COMMON="--max_iters 10000 --patience 6 --save_ckpt 0"
run_group () {  # id, flags, note
  for seed in 1337 2 3; do
    run="$1_s${seed}"
    python experiments/train.py --run "$run" --seed $seed $2 $COMMON --note "$3 (seed $seed)" > "experiments/logs/$run.log" 2>&1
    echo "$run: $(tail -n 1 experiments/logs/$run.log)"
  done
}
run_group r07_rope_rms      "--pos rope --norm rmsnorm"                          "r04 + RMSNorm"
run_group r08_rope_rms_init "--pos rope --norm rmsnorm --init nanogpt"           "r07 + nanoGPT init"
run_group r09_combo         "--pos rope --norm rmsnorm --init nanogpt --tie 1"   "r08 + weight tying"
echo PHASE2B_DONE
