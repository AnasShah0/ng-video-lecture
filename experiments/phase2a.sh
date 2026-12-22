#!/usr/bin/env bash
# Phase 2a: each architecture change alone vs run 0, 3 seeds each (same seeds as r00_baseline/r00_seed2/r00_seed3).
# max_iters 10000 + patience 6: a run stops 1500 steps after its best val, so no change is cut off before its best.
cd "$(dirname "$0")/.." || exit 1
export PYTHONIOENCODING=utf-8
mkdir -p experiments/logs
COMMON="--max_iters 10000 --patience 6 --save_ckpt 0"
declare -A FLAG=( [gelu]="--act gelu" [rmsnorm]="--norm rmsnorm" [tie]="--tie 1" [rope]="--pos rope" [swiglu]="--act swiglu" [init]="--init nanogpt" )
declare -A NOTE=( [gelu]="ReLU -> GELU" [rmsnorm]="LayerNorm -> RMSNorm" [tie]="tie token embedding and output weights" [rope]="learned positions -> RoPE" [swiglu]="ReLU MLP -> SwiGLU (hidden 1024, same params)" [init]="nanoGPT init: residual proj std 0.02/sqrt(2*n_layer)" )
i=1
for name in gelu rmsnorm tie rope swiglu init; do
  id=$(printf "r%02d" $i)
  for seed in 1337 2 3; do
    run="${id}_${name}_s${seed}"
    python experiments/train.py --run "$run" --seed $seed ${FLAG[$name]} $COMMON --note "${NOTE[$name]} (seed $seed)" > "experiments/logs/$run.log" 2>&1
    echo "$run: $(tail -n 1 experiments/logs/$run.log)"
  done
  i=$((i+1))
done
echo PHASE2A_DONE
