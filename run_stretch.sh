#!/usr/bin/env bash
# Same memory problem (colour from 6 bounces back, ~13 bounces per video), but with the
# ball slowed down so the same events are spread over more frames.
# Tests the one thing chunking is meant to buy: the event level should not care how
# many frames an event lasts, while a flat model has to look back over all of them.
# (The 160-frame, normal-speed case is already in results_len_160.)
set -e
run() {  # run <length> <speed> <batch>
  C="--length $1 --speed $2 --batch $3 --steps 30000 --eval_every 5000"
  for seed in 0 1; do
    python train.py --mode flat_tf  --lr 3e-4 --tf_layers 4 $C --seed $seed --out "results_stretch_$1/flat_tf"
    python train.py --mode surprise $C --seed $seed --out "results_stretch_$1/surprise_gru"
    python train.py --mode oracle   $C --seed $seed --out "results_stretch_$1/oracle_gru"
  done
}
run 640 0.25 16
run 1280 0.125 8
for d in results_stretch_*/*; do echo "== $d"; python summarize.py "$d"; done
