#!/usr/bin/env bash
# Strongest flat baseline: RoPE Transformer plus extra loss weight on surprising frames.
# Same settings and weights as run_controls.sh, with --pos rope.
set -e
run() {  # run <length> <speed> <batch> <steps> <weight>
  for seed in 0 1 2; do
    python train.py --mode flat_tf --pos rope --lr 3e-4 --tf_layers 4 --length $1 --speed $2 --batch $3 \
      --steps $4 --boundary_weight $5 --pretrain_steps 10000 --floor 0.1 --eval_every 10000 \
      --seed $seed --out "results_rope_weighted_$1"
  done
}
run 5120 0.03125 2 70000 400
run 2560 0.0625  4 50000 200
for d in results_rope_weighted_*; do echo "== $d"; python summarize.py "$d"; done
