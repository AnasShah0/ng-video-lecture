#!/usr/bin/env bash
# Idea A: Scale-Tied Hourglass. One pair of shared blocks applied at char, 2x and 4x pooled resolutions.
# Same training settings as r10 (dropout 0.2, wd 0.01, constant LR) so only the architecture changes.
# Controls: flat looped model with the same stored blocks and the same number of block applications (10),
# and the untied hourglass (separate block per visit, ~2.6M). Leak test passed for all three.
cd "$(dirname "$0")/.." || exit 1
export PYTHONIOENCODING=utf-8
BASE="--pos rope --norm rmsnorm --n_embd 192 --n_head 3 --max_iters 20000 --patience 6 --save_ckpt 0"
group () {
  for seed in 1337 2; do
    run="$1_s${seed}"
    python experiments/train.py --run "$run" --seed $seed $BASE $2 --note "$3 (seed $seed)" > "experiments/logs/$run.log" 2>&1
    echo "$run: $(tail -n 1 experiments/logs/$run.log)"
  done
}
group r13_hg_tied   "--arch hourglass --n_unique 2 --levels 2 --hg_tied 1" "IDEA A: scale-tied hourglass, 2 shared blocks x 5 visits (char/2x/4x)"
group r13_loop      "--arch loop --n_unique 2 --loops 5"                   "control: flat looped, 2 shared blocks x 5 loops"
group r13_hg_untied "--arch hourglass --n_unique 1 --levels 2 --hg_tied 0" "control: untied hourglass, 1 block per visit"
echo IDEAA_DONE
