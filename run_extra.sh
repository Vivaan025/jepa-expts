#!/usr/bin/env bash
# Fairness checks for the baselines. Run after run_all.sh.
#  1. a flat baseline with a full-context Transformer predictor
#  2. the fixed-stride baseline at several other strides
set -e
for seed in 0 1 2; do
  python train.py --mode flat_tf --seed "$seed" "$@"
  for stride in 6 8 16 24; do
    python train.py --mode fixed --stride "$stride" --seed "$seed" --out "results_stride$stride" "$@"
  done
done
python summarize.py
for stride in 6 8 16 24; do echo "fixed, stride $stride"; python summarize.py "results_stride$stride"; done
