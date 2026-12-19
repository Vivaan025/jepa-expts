#!/usr/bin/env bash
# Stretch test, second version. Two changes from run_stretch.sh:
#  - the frame encoder is trained for 10k steps at normal speed, then frozen
#    (in the first version it forgot the ball's colour once the ball was slow)
#  - a boundary also needs a sizeable error spike (--floor), to stop false boundaries
set -e
run() {  # run <length> <speed> <batch>
  C="--length $1 --speed $2 --batch $3 --steps 40000 --pretrain_steps 10000 --floor 0.1 --eval_every 5000"
  for seed in 0 1; do
    python train.py --mode flat_tf  --lr 3e-4 --tf_layers 4 $C --seed $seed --out "results_stretch2_$1/flat_tf"
    python train.py --mode surprise $C --seed $seed --out "results_stretch2_$1/surprise_gru"
    python train.py --mode oracle   $C --seed $seed --out "results_stretch2_$1/oracle_gru"
  done
}
run 640 0.25 16
run 1280 0.125 8
for d in results_stretch2_*/*; do echo "== $d"; python summarize.py "$d"; done
