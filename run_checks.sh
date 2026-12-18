#!/usr/bin/env bash
# Second round of baseline checks. Run after run_all.sh and run_extra.sh.
set -e
TF="--mode flat_tf --lr 3e-4 --tf_layers 4 --steps 30000"
for seed in 0 1 2; do
  # 1. can the flat Transformer do the task at all when given the labels? (sanity check)
  python train.py $TF --supervised --seed "$seed" --out results_tf_supervised
  # 2. a better-tuned flat Transformer, trained by prediction only
  python train.py $TF --seed "$seed" --out results_tf_tuned
  # 3. flat models with extra loss weight on surprising frames (no hierarchy)
  python train.py $TF --boundary_weight 13 --seed "$seed" --out results_tf_weighted
  python train.py --mode flat --boundary_weight 13 --seed "$seed" --out results_gru_weighted
  # 4. longer fixed strides
  for stride in 32 48; do
    python train.py --mode fixed --stride "$stride" --seed "$seed" --out "results_stride$stride"
  done
done
for d in results_tf_supervised results_tf_tuned results_tf_weighted results_gru_weighted results_stride32 results_stride48; do
  echo "== $d"; python summarize.py "$d"
done
