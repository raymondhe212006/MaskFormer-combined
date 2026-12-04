"""Compare the per-epoch metrics of the two fallback modes written by fallback_cb.FallbackMode.

Usage:  python profiling/compare_fallback.py [profiling/out]
"""
import json
import re
import sys
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "out")
KEYS = re.compile(r"(^val/loss$|^val/final_loss$|^train/final_loss$|^train/loss$|final_classification_query_(eff|fr)$|final_mask_mask_(bce|dice)$|final_regression_e_abs_norm_res$)")


TAG = sys.argv[2] if len(sys.argv) > 2 else ""  # e.g. _cont for the warm-started continuation


def load(mode):
    f = out / f"fallback_{mode}{TAG}.jsonl"
    if not f.exists():
        return {}
    return {r["epoch"]: r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if r}


runs = {m: load(m) for m in ("all", "one")}
for m, r in runs.items():
    print(f"{m}: {len(r)} epochs" if r else f"{m}: no results ({out / f'fallback_{m}.jsonl'} missing)")
if not all(runs.values()):
    sys.exit(1)

epochs = sorted(set(runs["all"]) & set(runs["one"]))
keys = sorted({k for m in runs.values() for r in m.values() for k in r["metrics"] if KEYS.search(k)})
print(f"\n'all' = fallback attends to every hit (current).  'one' = fallback attends to a single hit.\n")
print(f"{'metric':<46}{'epoch':>6}{'all':>13}{'one':>13}{'one-all':>12}")
for k in keys:
    for e in epochs:
        a, b = runs["all"][e]["metrics"].get(k), runs["one"][e]["metrics"].get(k)
        if a is None or b is None:
            continue
        print(f"{k:<46}{e:>6}{a:>13.4f}{b:>13.4f}{b - a:>+12.4f}")
    print()

layers = sorted({int(m.group(1)) for r in runs["all"].values() for k in r["metrics"] if (m := re.match(r"mask/L(\d+)/", k))})
if layers:
    print("-- q_ca attention mask: fraction of completely empty tiles (skippable by a block-sparse kernel) --")
    print("   raw = hits in the order they arrive; oracle = best-case regrouping of hits per query.")
    print("   'nonfull' leaves out the queries that attend to every hit.\n")
    cols = [("density", "density"), ("full_rows", "full rows"), ("empty_raw_64x64", "empty 64x64 raw"),
            ("empty_oracle_64x64", "empty 64x64 oracle"), ("empty_oracle_128x128", "empty 128x128 oracle"),
            ("nonfull_empty_oracle_64x64", "nonfull 64x64 oracle")]
    for key, label in cols:
        print(f"{label}   (all / one)")
        print(f"{'epoch':>7}" + "".join(f"{'L' + str(l):>16}" for l in layers))
        for e in epochs:
            cells = []
            for l in layers:
                a = runs["all"][e]["metrics"].get(f"mask/L{l}/{key}")
                b = runs["one"][e]["metrics"].get(f"mask/L{l}/{key}")
                cells.append("n/a".rjust(16) if a is None or b is None else f"{a:>7.1%} /{b:>6.1%}")
            print(f"{e:>7}" + "".join(cells))
        print()
print(f"{'epoch time (s)':<46}" + "".join(f"  e{e}: all {runs['all'][e]['seconds']:.0f} / one {runs['one'][e]['seconds']:.0f}" for e in epochs))
