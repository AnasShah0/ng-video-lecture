#!/usr/bin/env bash
# Phase 2c: shrink the model. Chosen config (RoPE + RMSNorm) at 6 smaller sizes (2 seeds),
# and the baseline architecture at the same sizes (1 seed) for the val-vs-params curve.
# Head size kept at 64. Dropout, LR, etc. unchanged from run 0. max_iters 20000 + patience 6 so small models
# that overfit later are not cut off.
cd "$(dirname "$0")/.." || exit 1
export PYTHONIOENCODING=utf-8
COMMON="--max_iters 20000 --patience 6 --save_ckpt 0"
NEW="--pos rope --norm rmsnorm"
SIZES=("6 256 4" "4 256 4" "6 192 3" "4 192 3" "6 128 2" "4 128 2")
one () {  # run, seed, flags, note
  python experiments/train.py --run "$1" --seed $2 $3 $COMMON --note "$4 (seed $2)" > "experiments/logs/$1.log" 2>&1
  echo "$1: $(tail -n 1 experiments/logs/$1.log)"
}
for pass in "new 1337" "base 1337" "new 2"; do
  set -- $pass; arch=$1; seed=$2
  for s in "${SIZES[@]}"; do
    set -- $s; L=$1; C=$2; H=$3
    if [ $arch = new ]; then
      one "r10_new_L${L}_C${C}_s${seed}" $seed "$NEW --n_layer $L --n_embd $C --n_head $H" "shrink: RoPE+RMSNorm at ${L}L/${C}d/${H}H"
    else
      one "r11_base_L${L}_C${C}_s${seed}" $seed "--n_layer $L --n_embd $C --n_head $H" "shrink: baseline arch at ${L}L/${C}d/${H}H"
    fi
  done
done
echo PHASE2C_DONE
