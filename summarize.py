"""Print mean +/- std over seeds for every mode found in results/."""
import glob, json, statistics as st, sys

KEYS = ["next_colour_acc", "boundary_f1", "boundary_precision", "boundary_recall", "cur_colour_acc", "segments_per_seq"]
runs = {}
for f in glob.glob((sys.argv[1] if len(sys.argv) > 1 else "results") + "/*.json"):
    r = json.load(open(f))
    runs.setdefault(r["args"]["mode"], []).append(r)

print(f"{'mode':<10}{'n':>3}{'params':>9}" + "".join(f"{k:>22}" for k in KEYS))
for mode in ["flat", "flat_tf", "fixed", "surprise", "oracle"]:
    rs = runs.get(mode, [])
    if not rs:
        continue
    row = f"{mode:<10}{len(rs):>3}{rs[0]['params']:>9}"
    for k in KEYS:
        xs = [r["final"][k] for r in rs]
        row += f"{st.mean(xs):>14.3f} +/-{(st.stdev(xs) if len(xs) > 1 else 0):.3f}"
    if "ms_per_step" in rs[0]:
        row += f"   {st.mean(r['ms_per_step'] for r in rs):.0f} ms/step, {max(r['peak_gpu_mb'] for r in rs)} MB peak"
    print(row)
