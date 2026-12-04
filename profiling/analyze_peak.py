"""Find where GPU memory peaks in a torch.profiler chrome trace (profile_memory=True).

Usage:  python -I profiling/analyze_peak.py [profiling/out/trace.json] [--bins 40]

Reads the "[memory]" events (timestamped "Total Allocated" on the CUDA device), finds the
peak, and reports which ops were running at that moment plus a coarse timeline of the
allocated memory so you can see which stage makes it grow. Needs no GPU or Docker.
"""

import argparse
import bisect
import json
from pathlib import Path

GIB = 2**30


def load(path):
    events = json.loads(Path(path).read_text(encoding="utf-8"))["traceEvents"]
    mem = []
    for e in events:
        if e.get("name") == "[memory]":
            a = e.get("args", {})
            if a.get("Device Type") == 1:  # CUDA
                mem.append((e["ts"], a["Total Allocated"], a.get("Bytes", 0), a.get("Device Id")))
    mem.sort()
    ops = [e for e in events if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "user_annotation", "python_function", "cuda_runtime") and "dur" in e]
    ops.sort(key=lambda e: e["ts"])
    return mem, ops


def enclosing(ops, starts, ts):
    """All ops whose [ts, ts+dur] contains ts, outermost first."""
    hits = []
    i = bisect.bisect_right(starts, ts)
    for e in ops[max(0, i - 4000) : i]:
        if e["ts"] <= ts <= e["ts"] + e["dur"]:
            hits.append(e)
    return sorted(hits, key=lambda e: -e["dur"])


def short(e):
    dims = e.get("args", {}).get("Input Dims")
    return f"{e['name'][:70]}" + (f"  dims={str(dims)[:90]}" if dims else "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", nargs="?", default="profiling/out/trace.json")
    p.add_argument("--bins", type=int, default=40)
    args = p.parse_args()

    mem, ops = load(args.trace)
    if not mem:
        raise SystemExit("no CUDA [memory] events: was the profiler run with profile_memory=True?")
    starts = [e["ts"] for e in ops]

    ts_peak, peak, _, dev = max(mem, key=lambda m: m[1])
    print(f"CUDA memory events: {len(mem)}   device {dev}")
    print(f"peak allocated: {peak / GIB:.2f} GiB at t={(ts_peak - mem[0][0]) / 1e6:.2f}s into the trace\n")

    print("ops running at the peak (outermost first):")
    for e in enclosing(ops, starts, ts_peak)[:12]:
        print(f"  {e['dur'] / 1e6:8.3f}s  {short(e)}")

    print("\nlargest single allocations in the 2s before the peak:")
    window = [m for m in mem if ts_peak - 2e6 <= m[0] <= ts_peak and m[2] > 0]
    for ts, _, nbytes, _ in sorted(window, key=lambda m: -m[2])[:8]:
        inner = enclosing(ops, starts, ts)
        what = short(inner[-1]) if inner else "?"
        print(f"  {nbytes / GIB:6.2f} GiB  t={(ts - mem[0][0]) / 1e6:7.2f}s  in {what}")

    print(f"\ntimeline ({args.bins} bins, max allocated per bin):")
    t0, t1 = mem[0][0], mem[-1][0]
    width = max(1, (t1 - t0) / args.bins)
    for b in range(args.bins):
        lo, hi = t0 + b * width, t0 + (b + 1) * width
        inbin = [m for m in mem if lo <= m[0] < hi]
        if not inbin:
            continue
        top = max(inbin, key=lambda m: m[1])
        inner = enclosing(ops, starts, top[0])
        what = short(inner[-1]) if inner else "?"
        bar = "#" * int(40 * top[1] / peak)
        print(f"  {(lo - t0) / 1e6:6.1f}s {top[1] / GIB:6.2f} GiB {bar:<40} {what[:60]}")


if __name__ == "__main__":
    main()
