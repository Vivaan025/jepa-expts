#!/usr/bin/env bash
# Final table for the toy stage: every model under one identical setup
# (encoder trained 10k steps then frozen, boundary floor on, 30k steps, 3 seeds),
# at the standard video length. Replaces the earlier tables, which mixed setups.
set -e
C="--steps 30000 --pretrain_steps 10000 --floor 0.1 --eval_every 10000"
for seed in 0 1 2; do
  python train.py --mode flat     $C --seed $seed --out results_final/flat_gru
  python train.py --mode flat_tf  --lr 3e-4 --tf_layers 4 $C --seed $seed --out results_final/flat_tf
  python train.py --mode fixed --stride 12 $C --seed $seed --out results_final/fixed12
  python train.py --mode fixed --stride 24 $C --seed $seed --out results_final/fixed24
  python train.py --mode surprise $C --seed $seed --out results_final/surprise
  python train.py --mode oracle   $C --seed $seed --out results_final/oracle
done
for d in results_final/*; do echo "== $d"; python summarize.py "$d"; done
