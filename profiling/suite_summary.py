"""Report of run_suite.ps1: speed, memory and correctness of custom vs SDPA efficient vs flex, per precision mode.

    python suite_summary.py <out_dir> variant1 variant2 ...

Reads <out_dir>/suite_<variant>_step.json and _kernel.json (suite_cb.py), prints the tables and writes
<out_dir>/suite.csv with every number. Exit code 0 only if custom passes correctness everywhere it was run.

Correctness rules (flex and efficient are judged by the same rules, only custom decides the exit code)
  attention call  finite and every relative error (out, dq, dk, dv) vs float64 <= KERNEL_TOL of the mode
  full step       finite, and every quantity: diff vs reference <= max(floor of its kind, MARGIN * diff of SDPA
                  efficient in the same mode vs the reference). The reference is fp32 SDPA efficient, so in fp32 mode
                  only the floors apply to the other backends.
"""
import csv
import json
import math
import os
import sys
from pathlib import Path

BACKENDS = ("efficient", "flex", "custom")
KERNEL_TOL = {"fp32": 1e-3, "fp16": 2e-2, "bf16": 2e-2, "mixed": 2e-2}
FLOOR = {"loss": 1e-3, "out": 1e-2, "mask": 1e-3, "grad": 2e-2}
MARGIN = float(os.environ.get("SUITE_MARGIN", "3"))
KINDS = ("loss", "out", "mask", "grad")
CSV = []  # variant, level, mode, item, backend, metric, value


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def ratio(a, b):
    return f"{a / b:.2f}x" if a is not None and b else "-"


def fmt(x, digits, width=12):
    return f"{'-':>{width}}" if x is None else f"{x:>{width}.{digits}f}"


def head(first, width=24):
    return f"    {first:<{width}}" + "".join(f"{b:>12}" for b in BACKENDS) + f"{'vs efficient':>15}{'vs flex':>10}"


def line(name, vals, digits, width=24):
    """The last two columns are other / custom (above 1x: custom is faster / smaller)."""
    c = vals.get("custom")
    return (f"    {name:<{width}}" + "".join(fmt(vals.get(b), digits) for b in BACKENDS)
            + f"{ratio(vals.get('efficient'), c):>15}{ratio(vals.get('flex'), c):>10}")


# ---------------------------------------------------------------- full step
def step_correct(batches, mode, backend):
    """(passed, quantities within limits, total, worst diff per kind, targets moved, note) over all batches."""
    ok_n = total = moved = 0
    worst = dict.fromkeys(KINDS, 0.0)
    finite = True
    for b in batches:
        r = b["runs"].get(f"{mode}:{backend}")
        if r is None or "error" in r:
            return False, 0, 0, None, None, "not run" if r is None else r["error"]
        eff = b["runs"].get(f"{mode}:efficient", {}).get("dist", {})
        finite &= r["finite"]
        moved += r["moved"]
        for q, d in r["dist"].items():
            diff, kind = d["diff"], d["kind"]
            floor = eff.get(q, {}).get("diff", 0.0)
            limit = max(FLOOR[kind], MARGIN * floor if math.isfinite(floor) else 0.0)
            good = math.isfinite(diff) and diff <= limit
            ok_n += good
            total += 1
            worst[kind] = diff if not math.isfinite(diff) else max(worst[kind], diff)
    return finite and ok_n == total, ok_n, total, worst, moved, "" if finite else "non-finite loss or gradient"


def step_report(variant, d):
    if d is None or not d.get("batches"):
        print("  full step: NO RESULT (see the .log)" + (f"\n{d['error']}" if d and d.get("error") else ""))
        return {}, False
    batches, modes, numbers, all_ok = d["batches"], d["modes"], {}, bool(d.get("complete"))
    if not all_ok:
        print("  full step: INCOMPLETE run")
    print(f"\n  A. full step correctness vs {batches[0]['reference']}, matching pinned ({len(batches)} batches, {d.get('decoder')})")
    print(f"    {'mode / backend':<20}{'within':>9}{'loss':>10}{'outputs':>10}{'masks':>10}{'grads':>10}{'moved':>7}  result")
    for mode in modes:
        for backend in BACKENDS:
            ok, n, total, worst, moved, note = step_correct(batches, mode, backend)
            if worst is None and note == "not run" and backend != "custom":
                print(f"    {mode + ' ' + backend:<20}  skipped")
            elif worst is None:
                print(f"    {mode + ' ' + backend:<20}  ERROR {note}")
            else:
                print(f"    {mode + ' ' + backend:<20}{f'{n}/{total}':>9}" + "".join(f"{worst[k]:>10.1e}" for k in KINDS)
                      + f"{moved:>7}  " + ("yardstick" if backend == "efficient" and not note else "PASS" if ok else "FAIL") + (f" ({note})" if note else ""))
                for k in KINDS:
                    CSV.append([variant, "step", mode, "all", backend, f"worst_diff_{k}", worst[k]])
                CSV.append([variant, "step", mode, "all", backend, "within_limits", f"{n}/{total}"])
                CSV.append([variant, "step", mode, "all", backend, "targets_moved", moved])
            numbers.setdefault(mode, {})[f"ok_{backend}"] = ok
            if backend == "custom":
                all_ok &= ok

    for title, keys, agg, digits in (("B. full step time, ms", ("forward_ms", "decoder_fwd_ms", "loss_ms", "backward_ms", "step_ms"), "mean", 0),
                                     ("C. full step peak memory, GiB", ("forward_peak_gib", "backward_peak_gib", "step_peak_gib", "step_above_base_gib"), "max", 2)):
        if not any(b["perf"] for b in batches):
            break
        print(f"\n  {title}\n" + head("mode / phase"))
        for mode in modes:
            for key in keys:
                vals = {}
                for backend in BACKENDS:
                    xs = [b["perf"].get(f"{mode}:{backend}", {}).get(key) for b in batches]
                    if all(x is not None for x in xs):
                        vals[backend] = max(xs) if agg == "max" else sum(xs) / len(xs)
                        CSV.append([variant, "step", mode, "all", backend, key, vals[backend]])
                print(line(f"{mode} {key}", vals, digits, 28 if len(key) > 17 else 24))
                if key in ("step_ms", "step_peak_gib"):
                    numbers.setdefault(mode, {})[key] = vals
    errors = sorted({f"{run}: {p['error']}" for b in batches for run, p in b["perf"].items() if "error" in p})
    for e in errors:
        print(f"    timing error {e}")
    return numbers, all_ok


# ---------------------------------------------------------------- attention only
def call_cost(call, key, backend):
    """(ms, MiB). flex includes BlockMask creation as the skip decoder pays it: one build per layer (mask and its
    transpose) charged to q_ca, memory of both masked calls measured with the build."""
    r = call.get(backend, {})
    ms, mib = r.get("ms"), r.get("mib")
    if backend == "flex" and "flex+bm" in call:
        mib = call["flex+bm"].get("mib")
        if key.endswith(" q_ca") and ms is not None:
            build = call.get("bm build", {}).get("ms")
            ms = None if build is None else ms + build
    return ms, mib


def kernel_report(variant, d):
    if d is None or not d.get("calls"):
        print("  attention only: NO RESULT (see the .log)")
        return {}, False
    calls, modes, numbers, all_ok = d["calls"], d["modes"], {}, bool(d.get("complete"))
    if not all_ok:
        print("  attention only: INCOMPLETE run")
    print(f"\n  D. attention call correctness: max relative error vs float64 ({len(calls)} calls)")
    print("    " + f"{'mode / call':<24}" + "".join(f"{b:>12}" for b in BACKENDS))
    for mode in modes:
        passed = dict.fromkeys(BACKENDS, 0)
        for key, c in calls.items():
            m = c["modes"].get(mode, {})
            text = f"    {mode + ' ' + key:<24}"
            for b in BACKENDS:
                r = m.get(b, {})
                if "errs" not in r:
                    text += f"{'-' if not r and b != 'custom' else 'ERR':>12}"
                    continue
                worst = float("nan") if any(math.isnan(e) for e in r["errs"]) else max(r["errs"])
                good = r["nonfinite"] == 0 and worst <= KERNEL_TOL[mode]
                passed[b] += good
                text += f"{worst:>12.1e}"
                for name, e in zip(("out", "dq", "dk", "dv"), r["errs"]):
                    CSV.append([variant, "kernel", mode, key, b, f"err_{name}", e])
            print(text)
        ran = {b for b in BACKENDS if b == "custom" or any(b in c["modes"].get(mode, {}) for c in calls.values())}
        print(f"    {mode + f' passed (<= {KERNEL_TOL[mode]:g})':<24}"
              + "".join(f"{f'{passed[b]}/{len(calls)}' if b in ran else '-':>12}" for b in BACKENDS))
        ok = passed["custom"] == len(calls)
        numbers.setdefault(mode, {})["ok_custom"] = ok
        all_ok &= ok
        errors = sorted({f"{b}: {r['error']}" for c in calls.values() for b, r in c["modes"].get(mode, {}).items() if isinstance(r, dict) and "error" in r})
        for e in errors[:4]:
            print(f"      {e}")

    for title, idx, agg, label, digits, key_name in (("E. attention call time, ms (forward + backward)", 0, sum, "all calls", 2, "ms"),
                                                    ("F. attention call peak memory above the inputs, MiB", 1, max, "largest call", 0, "mib")):
        if not any(call_cost(c["modes"].get(m, {}), k, "custom")[idx] is not None for k, c in calls.items() for m in modes):
            break
        print(f"\n  {title}; flex includes BlockMask creation\n" + head("mode / call"))
        for mode in modes:
            table = {k: {b: call_cost(c["modes"].get(mode, {}), k, b)[idx] for b in BACKENDS} for k, c in calls.items()}
            for key, vals in table.items():
                print(line(f"{mode} {key}", vals, digits))
                for b, v in vals.items():
                    if v is not None:
                        CSV.append([variant, "kernel", mode, key, b, key_name, v])
            total = {b: agg(t[b] for t in table.values()) for b in BACKENDS if all(t[b] is not None for t in table.values())}
            print(line(f"{mode} {label}", total, digits))
            numbers.setdefault(mode, {})[key_name] = total
    return numbers, all_ok


def overview(results):
    print(f"\n{'=' * 30} overview {'=' * 30}")
    print("  ratios are other / custom: above 1x custom is faster / uses less memory")
    for level, key, title in (("step", "step_ms", "full step speedup"), ("step", "step_peak_gib", "full step memory (times less)"),
                              ("kernel", "ms", "attention speedup (all calls)"), ("kernel", "mib", "attention memory (largest call, times less)")):
        print(f"\n  {title}\n    {'variant':<14}{'mode':<8}{'vs efficient':>14}{'vs flex':>10}")
        for v, r in results.items():
            for mode, n in r[level][0].items():
                x = n.get(key, {})
                print(f"    {v:<14}{mode:<8}{ratio(x.get('efficient'), x.get('custom')):>14}{ratio(x.get('flex'), x.get('custom')):>10}")
    print(f"\n  correctness of custom\n    {'variant':<14}{'mode':<8}{'full step':>11}{'attention calls':>18}")
    for v, r in results.items():
        for mode in dict.fromkeys([*r["step"][0], *r["kernel"][0]]):
            cell = lambda level: "-" if mode not in r[level][0] else "PASS" if r[level][0][mode].get("ok_custom") else "FAIL"
            print(f"    {v:<14}{mode:<8}{cell('step'):>11}{cell('kernel'):>18}")


def main():
    out, variants = Path(sys.argv[1]), sys.argv[2:]
    results, ok = {}, True
    for v in variants:
        print(f"\n{'=' * 30} {v} {'=' * 30}")
        results[v] = {"step": ({}, True), "kernel": ({}, True)}
        if os.environ.get("SKIP_STEP") != "1":
            results[v]["step"] = step_report(v, load(out / f"suite_{v}_step.json"))
        if os.environ.get("SKIP_KERNEL") != "1":
            results[v]["kernel"] = kernel_report(v, load(out / f"suite_{v}_kernel.json"))
        ok &= results[v]["step"][1] and results[v]["kernel"][1]
    overview(results)
    with open(out / "suite.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "level", "mode", "item", "backend", "metric", "value"])
        w.writerows(CSV)
    print(f"\n  every number: {out / 'suite.csv'}")
    print(f"  custom correctness overall: {'PASS' if ok else 'FAIL (or missing results)'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
