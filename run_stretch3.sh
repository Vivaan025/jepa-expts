#!/usr/bin/env bash
# Stretch test, third round: same setup as run_stretch2.sh, pushed to longer videos,
# with three seeds, to see whether the flat Transformer's wobble at 1280 frames grows.
# Longer videos mean fewer videos per step, so the longer settings train for more steps.
set -e
run() {  # run <length> <speed> <batch> <steps> <modes...>
  L=$1; C="--length $1 --speed $2 --batch $3 --steps $4 --pretrain_steps 10000 --floor 0.1 --eval_every 10000"; shift 4
  for seed in 0 1 2; do
    for mode in "$@"; do
      if [ "$mode" = flat_tf ]; then
        python train.py --mode flat_tf --lr 3e-4 --tf_layers 4 $C --seed $seed --out "results_stretch3_$L/flat_tf"
      else
        python train.py --mode surprise $C --seed $seed --out "results_stretch3_$L/surprise_gru"
      fi
    done
  done
}
run 1280 0.125   8 40000 flat_tf            # three more Transformer seeds at the length where it wobbled
run 2560 0.0625  4 50000 flat_tf surprise
run 5120 0.03125 2 70000 flat_tf surprise
for d in results_stretch3_*/*; do echo "== $d"; python summarize.py "$d"; done
