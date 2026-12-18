"""Train each model on length-128 recall, evaluate at 128 / 512 / 2048.

usage: python run.py [--steps 3000] [--seeds 3] [--models transformer lstm fw_hebb fw_delta]
"""
import argparse, json, time
import torch
import torch.nn.functional as F
from tasks import make_batch
from models import build

N_KEYS, N_VALS, TRAIN_LEN = 32, 32, 128
EVAL_LENS = [128, 512, 2048]


@torch.no_grad()
def evaluate(model, length, device, n_batches=8):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(1234 + length)
    bs = max(4, 2048 * 16 // length)
    correct = total = 0
    for _ in range(n_batches):
        keys, vals_in, tgt, _ = make_batch(bs, length, N_KEYS, N_VALS, device, gen=gen)
        pred = model(keys, vals_in).argmax(-1)
        m = tgt >= 0
        correct += (pred[m] == tgt[m]).sum().item()
        total += m.sum().item()
    model.train()
    return correct / total


def train_one(name, seed, steps, device):
    torch.manual_seed(seed)
    model = build(name, N_KEYS, N_VALS).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for step in range(1, steps + 1):
        keys, vals_in, tgt, _ = make_batch(64, TRAIN_LEN, N_KEYS, N_VALS, device)
        loss = F.cross_entropy(model(keys, vals_in).flatten(0, 1), tgt.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f"  [{name} s{seed}] step {step} loss {loss.item():.4f}", flush=True)
    res = {"model": name, "seed": seed, "params": n_params, "train_sec": round(time.time() - t0, 1),
           "final_loss": loss.item(), "acc": {str(L): evaluate(model, L, device) for L in EVAL_LENS}}
    print(" ", json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--models", nargs="+", default=["transformer", "lstm", "fw_hebb", "fw_delta"])
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = []
    for name in a.models:
        for seed in range(a.seeds):
            results.append(train_one(name, seed, a.steps, device))
            json.dump(results, open(a.out, "w"), indent=1)

    print(f"\n{'model':<12}{'params':>8}{'sec':>7}" + "".join(f"{'acc@' + str(L):>16}" for L in EVAL_LENS))
    for name in a.models:
        rs = [r for r in results if r["model"] == name]
        row = f"{name:<12}{rs[0]['params']:>8}{sum(r['train_sec'] for r in rs) / len(rs):>7.0f}"
        for L in EVAL_LENS:
            x = torch.tensor([r["acc"][str(L)] for r in rs])
            row += f"{x.mean().item():>9.3f} ±{(x.std().item() if len(rs) > 1 else 0):.3f}"
        print(row)
