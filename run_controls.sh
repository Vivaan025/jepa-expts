#!/usr/bin/env bash
# Last controls for the toy stage: give the flat Transformer every chance at the
# long lengths where it failed in run_stretch3.sh.
#  supervised - shown the colour labels: can it do the task at this length at all?
#  weighted   - prediction only, but with the loss on surprising frames scaled up by
#               about the number of frames per event (the simple no-hierarchy alternative)
set -e
run() {  # run <length> <speed> <batch> <steps> <weight>
  C="--mode flat_tf --lr 3e-4 --tf_layers 4 --length $1 --speed $2 --batch $3 --steps $4 --pretrain_steps 10000 --floor 0.1 --eval_every 10000"
  python train.py $C --supervised --seed 0 --out "results_controls_$1/supervised"
  for seed in 0 1; do
    python train.py $C --boundary_weight $5 --seed $seed --out "results_controls_$1/weighted"
  done
}
run 2560 0.0625  4 50000 200
run 5120 0.03125 2 70000 400
for d in results_controls_*/*; do echo "== $d"; python summarize.py "$d"; done
