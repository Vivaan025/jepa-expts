"""Train one model on the bouncing-ball task.

  python train.py --mode surprise --seed 0
  python train.py --mode flat --steps 20000 --res 64

Results are written to results/<mode>_s<seed>.json.
"""
import argparse, json, os, time
import torch
import bounce
from model import HJEPA


@torch.no_grad()
def evaluate(model, a, device, n_batches=20):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(999)
    tot = {}
    for _ in range(n_batches):
        _, stats = model(*bounce.make_batch(a.batch, a.length, a.res, device, gen, lag=a.lag, speed=a.speed))
        for k, v in stats.items():
            tot[k] = tot.get(k, 0.0) + v.item() / n_batches
    model.train()
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["flat", "flat_tf", "fixed", "surprise", "oracle"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--length", type=int, default=160)
    ap.add_argument("--res", type=int, default=32, choices=[16, 32, 64])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--stride", type=int, default=12)
    ap.add_argument("--tau", type=float, default=4.0)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--tf_layers", type=int, default=2, help="depth of the flat_tf predictor")
    ap.add_argument("--supervised", action="store_true", help="sanity check: let colour labels train the model")
    ap.add_argument("--boundary_weight", type=float, default=1.0, help="ablation: level-1 loss weight on surprising frames")
    ap.add_argument("--lag", type=int, default=bounce.LAG, help="how many bounces back the next colour depends on")
    ap.add_argument("--speed", type=float, default=1.0, help="ball speed multiplier; 0.25 means 4x more frames per bounce")
    ap.add_argument("--floor", type=float, default=0.0, help="boundary needs error above this fraction of the running max")
    ap.add_argument("--pretrain_steps", type=int, default=0,
                    help="train at normal ball speed for this many steps, then freeze the frame encoder and switch to --speed")
    ap.add_argument("--pos", default="sin", choices=["sin", "rope"], help="flat_tf position handling")
    ap.add_argument("--l2", default="gru", choices=["gru", "tf"], help="level-2 sequence model")
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    model = HJEPA(a.mode, a.res, bounce.K, a.lag, l2=a.l2, pos=a.pos, floor=a.floor, window=a.window, stride=a.stride, tau=a.tau,
                  tf_layers=a.tf_layers, supervised=a.supervised, boundary_weight=a.boundary_weight).to(device)
    n_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(("probe", "enc_target")))
    print(f"mode={a.mode} seed={a.seed} device={device} params={n_params} chance={1 / (bounce.K - 1):.3f}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=max(0.05, 2 / a.steps))

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.mode}_s{a.seed}.json")
    history, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        pre = step <= a.pretrain_steps
        loss, stats = model(*bounce.make_batch(a.batch, a.length, a.res, device, lag=a.lag, speed=1.0 if pre else a.speed))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_target()
        if step == a.pretrain_steps:  # from here on the frame encoder is fixed
            model.enc.requires_grad_(False)
            model.enc_target.load_state_dict(model.enc.state_dict())
            model.ema = 1.0
            print(f"step {step}: frame encoder frozen, ball speed now {a.speed}", flush=True)
        sched.step()
        if step % 200 == 0:
            print(f"step {step:6d} " + " ".join(f"{k}={v.item():.3f}" for k, v in stats.items()), flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(model, a, device)
            history.append({"step": step, **ev})
            print(f"EVAL {step:6d} " + " ".join(f"{k}={v:.3f}" for k, v in ev.items()), flush=True)
            json.dump({"args": vars(a), "params": n_params, "train_sec": round(time.time() - t0, 1), "ms_per_step": round(1000 * (time.time() - t0) / step, 1),
                       "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20) if device == "cuda" else 0,
                       "history": history, "final": ev}, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
