#!/usr/bin/env bash
# Runs all four modes for three seeds, then prints the comparison table.
# usage: bash run_all.sh [extra train.py args, e.g. --steps 20000 --res 64]
set -e
for seed in 0 1 2; do
  for mode in flat fixed surprise oracle; do
    python train.py --mode "$mode" --seed "$seed" "$@"
  done
done
python summarize.py
