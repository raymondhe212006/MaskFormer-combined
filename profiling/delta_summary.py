"""Does the rounded `out` in delta cause the bf16 dq error? Reads delta_<variant>.json (run_delta_test.ps1).

Usage: python profiling/delta_summary.py profiling/out pu pufree_sec pufree
"""
import json
import os
import sys

A, B = "custom_bf16", "custom_bf16_fp32delta"
out_dir, variants = sys.argv[1], sys.argv[2:]
missing = 0
for v in variants:
    path = os.path.join(out_dir, f"delta_{v}.json")
    if not os.path.exists(path):
        print(f"{v}: no result ({path})")
        missing += 1
        continue
    d = json.load(open(path, encoding="utf-8"))
    calls = d["calls"]
    print(f"\n===== {v}: relative error vs float64, current delta (rounded out) -> fp32 delta =====")
    print(f"  {'call':<16}{'dq':>22}{'dk':>22}{'dv (control)':>22}")
    for key, row in calls.items():
        if "errs" not in row.get(A, {}) or "errs" not in row.get(B, {}):
            print(f"  {key:<16}  ERROR {row.get(A, {}).get('error', '')} {row.get(B, {}).get('error', '')}")
            continue
        a, b = row[A]["errs"], row[B]["errs"]
        print(f"  {key:<16}" + "".join(f"{f'{a[i]:.1e} -> {b[i]:.1e}':>22}" for i in (1, 2, 3)))
    for name in ("custom", A, B):
        rows = [r[name] for r in calls.values() if "errs" in r.get(name, {})]
        if rows:
            print(f"  {name:<24} passed {sum(r['ok'] for r in rows):>2}/{len(rows)} (<= {d['tol']:g})   "
                  f"worst out {max(r['errs'][0] for r in rows):.1e}  worst dq {max(r['errs'][1] for r in rows):.1e}")
print("\nReading it: if dq drops a lot with the fp32 delta (and dv, which does not use delta, stays the same),")
print("the rounded out in delta is the cause. If dq barely moves, the explanation is wrong.")
sys.exit(1 if missing else 0)
