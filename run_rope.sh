#!/usr/bin/env bash
# Flat Transformer with rotary positions (RoPE), the modern standard, at the lengths
# where the sinusoidal one fell to chance. Same settings as run_stretch3.sh.
set -e
run() {  # run <length> <speed> <batch> <steps>
  for seed in 0 1 2; do
    python train.py --mode flat_tf --pos rope --lr 3e-4 --tf_layers 4 --length $1 --speed $2 --batch $3 \
      --steps $4 --pretrain_steps 10000 --floor 0.1 --eval_every 10000 --seed $seed --out "results_rope_$1"
  done
}
run 160  1.0     32 30000
run 2560 0.0625  4  50000
run 5120 0.03125 2  70000
for d in results_rope_*; do echo "== $d"; python summarize.py "$d"; done
