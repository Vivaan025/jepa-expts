# Surprise-chunked hierarchical JEPA (toy stage)

Tests one question: in an action-free, latent-only two-level JEPA, does cutting
segments where level 1 is surprised beat fixed-length segments?

## Task
A ball bounces in a box and changes colour at every bounce. The new colour is
determined by the colour six bounces earlier (`bounce.py`), so predicting it
needs long memory.

## Models (`model.py`, `--mode`)
| mode | level 2 segments |
|---|---|
| `flat` | none; level 1 gets a full-context GRU instead |
| `fixed` | every `--stride` frames |
| `surprise` | wherever level-1 prediction error spikes (ours) |
| `oracle` | true bounce frames (upper bound) |

## Run
Needs only PyTorch.

```bash
bash run_all.sh                       # 4 modes x 3 seeds, then the table
bash run_all.sh --steps 20000 --res 64
python train.py --mode surprise       # a single run
python summarize.py                   # table from results/
```

## Metrics
- `next_colour_acc`: just before a bounce, can a probe read the next colour from
  the model's features? Chance is 0.25. This is the main result.
- `boundary_f1`: do surprise boundaries land within 2 frames of true bounces?
- `cur_colour_acc`: is the current colour linearly readable from the frame
  embedding? If this sits at 0.20 the encoder has discarded colour and nothing
  else can work.

Probes are trained on detached features and never influence the model.

`fastweight_warmup/` is an unrelated, untested earlier benchmark.
