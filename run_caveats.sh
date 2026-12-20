#!/usr/bin/env bash
# Closes the two remaining caveats on run_controls.sh (same settings, more runs):
#   1. more seeds: supervised 1 -> 3, weighted 2 -> 3 (adds to the existing results_controls_* folders)
#   2. other loss weights at 5120 frames, where weight 400 failed
set -e
C="--mode flat_tf --lr 3e-4 --tf_layers 4 --pretrain_steps 10000 --floor 0.1 --eval_every 10000"
L1="--length 2560 --speed 0.0625 --batch 4 --steps 50000"
L2="--length 5120 --speed 0.03125 --batch 2 --steps 70000"

for seed in 1 2; do
  python train.py $C $L1 --supervised --seed $seed --out results_controls_2560/supervised
  python train.py $C $L2 --supervised --seed $seed --out results_controls_5120/supervised
done
python train.py $C $L1 --boundary_weight 200 --seed 2 --out results_controls_2560/weighted
python train.py $C $L2 --boundary_weight 400 --seed 2 --out results_controls_5120/weighted

for w in 25 100 1600; do
  for seed in 0 1; do
    python train.py $C $L2 --boundary_weight $w --seed $seed --out "results_weight_5120/w$w"
  done
done

for d in results_controls_*/* results_weight_5120/*; do echo "== $d"; python summarize.py "$d"; done
