#!/usr/bin/env bash
# Longer videos and longer memory gaps: accuracy, time per step and peak GPU memory.
# Exploratory: one seed. Each setting keeps ~12 frames per bounce, so the memory gap is ~12 x lag frames.
set -e
run() {  # run <tag> <length> <lag> <batch>
  C="--length $2 --lag $3 --batch $4 --steps 30000 --eval_every 5000"
  python train.py --mode flat_tf  --lr 3e-4 --tf_layers 4 $C --out "results_len_$1/flat_tf"
  python train.py --mode surprise $C --out "results_len_$1/surprise_gru"
  python train.py --mode oracle   $C --out "results_len_$1/oracle_gru"
  python train.py --mode surprise --l2 tf --lr 3e-4 --tf_layers 4 $C --out "results_len_$1/surprise_tf"
  python train.py --mode oracle   --l2 tf --lr 3e-4 --tf_layers 4 $C --out "results_len_$1/oracle_tf"
}
run 160 160 6 32
run 640 640 24 8
run 2560 2560 96 2
for d in results_len_*/*; do echo "== $d"; python summarize.py "$d"; done
