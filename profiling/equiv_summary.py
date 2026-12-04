"""Final report of run_custom_vs_efficient.ps1: correctness verdicts, full-step time/memory, kernel-only time/memory.

    python equiv_summary.py <out_dir> variant1 variant2 ...

Reads <out_dir>/equiv_<variant>_model.json (equiv_cb.py) and <out_dir>/equiv_<variant>_kernel.json (attncmp_cb.py).
Exit code 0 only if every requested pass of every variant is present and passed (skipped passes: SKIP_MODEL / SKIP_KERNEL=1).
"""
import json
import os
import sys
from pathlib import Path


SUMMARY = {}  # numbers of the variant being printed, for the table over all variants


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def mean(xs):
    return sum(xs) / len(xs)


def ratio(a, b):
    return f"{a / b:.2f}x" if a is not None and b else "-"


def num(x, width, digits=2):
    return f"{'-':>{width}}" if x is None else f"{x:>{width}.{digits}f}"


BACKENDS = ("efficient", "flex", "custom", "custom_bf16")


def table_head(first, width=24):
    return (f"    {first:<{width}}" + "".join(f"{b:>13}" for b in BACKENDS)
            + f"{'custom vs eff':>16}{'custom vs flex':>16}{'bf16 vs eff':>14}")


def table_row(name, vals, digits=2, width=24):
    """vals: backend -> value or None. The last two columns are other / custom: speedup, or 'times less' memory."""
    c = vals.get("custom")
    return (f"    {name:<{width}}" + "".join(num(vals.get(b), 13, digits) for b in BACKENDS)
            + f"{ratio(vals.get('efficient'), c):>16}{ratio(vals.get('flex'), c):>16}"
            f"{ratio(vals.get('efficient'), vals.get('custom_bf16')):>14}")


def model_report(d):
    if d is None:
        print("  full model: NO RESULT (the run failed before writing; see the .log)")
        return False
    if d.get("error"):
        print("  full model: ERROR\n" + d["error"])
        return False
    if not d.get("complete") or not d["batches"]:
        print(f"  full model: INCOMPLETE ({len(d['batches'])} batches written)")
        return False
    checks = [(b["batch"], k, c) for b in d["batches"] for k, c in b["checks"].items()]
    failed = [x for x in checks if not x[2]["ok"]]
    ok = all(b["passed"] for b in d["batches"])
    print(f"  full model ({d['decoder']}, {len(d['batches'])} batches): {len(checks) - len(failed)}/{len(checks)} quantities within limits => {'PASS' if ok else 'FAIL'}")
    print(f"    {'worst per kind':<16}{'custom-eff':>12}{'fp32-eff':>12}{'limit':>10}   quantity")
    for kind, label in (("loss", "loss"), ("out", "outputs"), ("mask", "attn masks"), ("grad", "gradients")):
        rows = [x for x in checks if x[2]["kind"] == kind]
        if rows:
            b, k, c = max(rows, key=lambda x: x[2]["diff"] / x[2]["limit"])
            print(f"    {label:<16}{c['diff']:>12.2e}{c['floor']:>12.2e}{c['limit']:>10.1e}   batch {b}: {k}")
    for b, k, c in failed[:15]:
        print(f"    FAIL batch {b}: {k}  diff {c['diff']:.2e} > limit {c['limit']:.2e}")
    if len(failed) > 15:
        print(f"    ... {len(failed) - 15} more, see the .log / .json")

    b16 = [(b["batch"], k, c) for b in d["batches"] for k, c in (b.get("bf16in") or {}).items()]
    if b16:
        print(f"  custom with bf16 inputs vs efficient (not part of the verdict): {sum(c['ok'] for _, _, c in b16)}/{len(b16)} within the same limits")
        for bi, k, c in [x for x in b16 if not x[2]["ok"]][:10]:
            print(f"    over: batch {bi}: {k}  diff {c['diff']:.2e} > limit {c['limit']:.2e}")
        t = d["batches"][0]["loss_terms"]
        names = [n for n in ("efficient", "custom", "custom_bf16in", "efficient_fp32", "efficient_dec32") if n in t]
        gap = sorted(t["efficient"], key=lambda k: -abs(t["custom"][k] - t["efficient"][k]))[:3]
        print(f"    {'batch 0 loss':<32}" + "".join(f"{n:>17}" for n in names))
        for k in gap:
            print(f"    {k:<32}" + "".join(f"{t[n][k]:>17.4f}" for n in names))
        print(f"    {'total':<32}" + "".join(f"{d['batches'][0]['loss'][n]:>17.4f}" for n in names))
    for b in d["batches"]:
        if "matching" in b:
            print(f"  batch {b['batch']}, targets matched to another query than in efficient (per layer): "
                  + "  ".join(f"{n} {v}" for n, v in b["matching"].items()))
        if b.get("pinned_error"):
            print(f"  batch {b['batch']}, pinned-matching check failed: {b['pinned_error']}")
    pin = [(b["batch"], k, c) for b in d["batches"] for k, c in (b.get("pinned") or {}).items()]
    if pin:
        over = [x for x in pin if not x[2]["ok"]]
        print(f"  matching pinned to efficient's, custom vs efficient: {len(pin) - len(over)}/{len(pin)} within limits")
        for bi, k, c in over[:10]:
            print(f"    over: batch {bi}: {k}  diff {c['diff']:.2e} > limit {c['limit']:.2e}")
    ctl = [b.get("control") for b in d["batches"]]
    if all(ctl):
        cks = [(k, c) for x in ctl for k, c in x["checks"].items()]
        cok = all(x["passed"] for x in ctl)
        verdicts = [x.get("verdict", "PASS" if x["passed"] else "FAIL") for x in ctl]
        verdict = "FAIL" if "FAIL" in verdicts else "INCONCLUSIVE" if "INCONCLUSIVE" in verdicts else "PASS"
        print(f"  fp32-decoder control: {sum(c['ok'] for _, c in cks)}/{len(cks)} within limits => {verdict}")
        if "verdict" in ctl[0]:
            print(f"    within the fixed limits alone: {sum(c['fixed_ok'] for _, c in cks)}/{len(cks)}; injected noise {ctl[0]['noise']:g}; "
                  f"deliberate {ctl[0]['bug']:g} error flagged on {', '.join(str(x['bug_caught']) for x in ctl)} quantities (per batch)")
            for kind, label in (("loss", "loss"), ("out", "outputs"), ("mask", "attn masks"), ("grad", "gradients")):
                rows = [x for x in cks if x[1]["kind"] == kind]
                if rows:
                    k, c = max(rows, key=lambda x: x[1]["diff"] / x[1]["limit"])
                    print(f"    {label:<12}custom {c['diff']:.2e}  noise {c['noise']:.2e}  bug {c['bug']:.2e}  limit {c['limit']:.1e}  ({k})")
        for k, c in [x for x in cks if not x[1]["ok"]][:15]:
            print(f"    FAIL {k}  diff {c['diff']:.2e} > limit {c['limit']:.2e}")
        ok = ok and cok
    else:
        print("  fp32-decoder control: not available in this result")
    terms = d["batches"][0].get("loss_terms")
    if terms:
        names = list(terms)
        big = max(terms["efficient"], key=lambda t: abs(terms["custom"][t] - terms["efficient"][t]))
        print(f"  batch 0, loss term that differs most ({big}):  " + "  ".join(f"{n} {terms[n][big]:.4f}" for n in names))

    errors = [b["flex_error"] for b in d["batches"] if b.get("flex_error")]
    if errors:
        print(f"  flex failed in the full step: {errors[0]}")
    perf = [b["perf"] for b in d["batches"] if b["perf"].get("efficient") and b["perf"].get("custom")]
    if perf:
        print("\n  full step, decoder eager (mean time / max memory over batches); flex includes BlockMask creation")
        print("  ratio columns: speedup of custom (time rows), times less memory with custom (gib rows); bf16 = custom with bf16 in/out")
        print(table_head(""))
        for key in perf[0]["efficient"]:
            agg = max if key.endswith("_gib") else mean
            vals = {r: agg([p[r][key] for p in perf]) for r in BACKENDS if all(p.get(r) for p in perf)}
            print(table_row(key, vals))
            if key in ("step_ms", "step_peak_gib"):
                SUMMARY[key] = vals
    return ok


def flex_cost(call, key):
    """(ms, MiB) of one flex call INCLUDING BlockMask creation, as the skip decoder pays it: one build per layer (it
    makes the mask and its transpose), charged to q_ca; the memory of both masked calls is measured with the build."""
    f, with_bm, build = call.get("flex", {}), call.get("flex+bm", {}), call.get("bm build")
    ms, mib = f.get("ms"), f.get("mib")
    if key.endswith("q_sa"):  # self-attention: no mask
        return ms, mib
    mib = with_bm.get("mib")
    if key.endswith(" q_ca") and ms is not None:
        ms = ms + build["ms"] if build else None
    return ms, mib


def kernel_report(d):
    if d is None or not d["calls"]:
        print("  attention kernel: NO RESULT (see the .log)")
        return False
    calls = d["calls"]
    # the verdict is about custom; efficient and flex are what it is compared with, their errors are shown for context
    bad = [k for k, v in calls.items() if not v.get("custom", {}).get("ok")]
    ok = not bad
    keys = sorted(calls, key=lambda s: (int(s.split()[1]), s))
    ms, mib = {}, {}
    for key in keys:
        c = calls[key]
        fms, fmib = flex_cost(c, key)
        ms[key] = {b: c.get(b, {}).get("ms") for b in BACKENDS}
        mib[key] = {b: c.get(b, {}).get("mib") for b in BACKENDS}
        ms[key]["flex"], mib[key]["flex"] = fms, fmib

    print(f"\n  attention kernel replay vs float64 reference ({len(calls)} calls, tolerance {d['tol']:g}) => {'PASS' if ok else 'FAIL'}")
    print(f"    {'max relative error':<24}" + "".join(f"{b:>13}" for b in BACKENDS))
    for key in keys:
        line = f"    {key:<24}"
        for b in BACKENDS:
            r = calls[key].get(b)
            line += f"{'-' if r is None else f'{max(r["errs"]):.1e}' if 'errs' in r else 'ERR':>13}"
        print(line + ("   FAIL" if key in bad else ""))
    for b in BACKENDS:
        n = [calls[k][b] for k in keys if b in calls[k]]
        if n:
            print(f"    {b}: within tolerance on {sum(bool(r.get('ok')) for r in n)}/{len(n)} calls" + ("" if b == "custom" else " (not part of the verdict)"))
            for err in sorted({r["error"] for r in n if r.get("error")})[:3]:
                print(f"      {err}")

    b16 = [calls[k]["custom_bf16"] for k in keys if "custom_bf16" in calls[k]]
    if b16:
        errs = [max(r["errs"]) for r in b16 if "errs" in r]
        print(f"    custom with bf16 inputs (vs float64 on the same rounded inputs): within tolerance on {sum(bool(r.get('ok')) for r in b16)}/{len(b16)} calls"
              + (f", worst {max(errs):.1e}" if errs else ""))

    if all(x is None for t in (ms, mib) for row in t.values() for x in row.values()):  # correctness-only run
        return ok

    for title, table, agg, label in (("time, ms (forward + backward)", ms, sum, "all attention"),
                                     ("peak memory above the inputs, MiB", mib, max, "largest call")):
        print(f"\n  attention only: {title}; flex includes BlockMask creation")
        print(table_head("call"))
        for key in keys:
            print(table_row(key, table[key]))
        total = {b: agg(table[k][b] for k in keys) for b in BACKENDS if all(table[k][b] is not None for k in keys)}
        print(table_row(label, total))
        SUMMARY["attn_ms" if agg is sum else "attn_mib"] = total
    return ok


def main():
    out, variants = Path(sys.argv[1]), sys.argv[2:]
    verdicts, numbers = {}, {}
    for v in variants:
        SUMMARY.clear()
        print(f"\n{'=' * 30} {v} {'=' * 30}")
        res = {}
        if os.environ.get("SKIP_MODEL") != "1":
            res["full model"] = model_report(load(out / f"equiv_{v}_model.json"))
        if os.environ.get("SKIP_KERNEL") != "1":
            res["kernel"] = kernel_report(load(out / f"equiv_{v}_kernel.json"))
        verdicts[v] = res
        numbers[v] = dict(SUMMARY)
    if any(numbers.values()):  # empty in a correctness-only run
        print(f"\n{'=' * 30} speedup and memory of custom, all variants {'=' * 30}")
        print("  speedup = other time / custom time; memory = other peak / custom peak (above 1x: custom is better)")
        print("  flex includes BlockMask creation")
        for key, title in (("step_ms", "full step speedup"), ("attn_ms", "attention speedup"),
                           ("step_peak_gib", "full step memory (times less)"), ("attn_mib", "attention memory, largest call (times less)")):
            print(f"\n  {title}\n    {'variant':<14}{'vs efficient':>14}{'vs flex':>14}{'bf16 vs eff':>14}")
            for v in variants:
                x = numbers[v].get(key, {})
                print(f"    {v:<14}{ratio(x.get('efficient'), x.get('custom')):>14}{ratio(x.get('flex'), x.get('custom')):>14}"
                      f"{ratio(x.get('efficient'), x.get('custom_bf16')):>14}")
    print(f"\n{'=' * 30} correctness: custom vs SDPA efficient {'=' * 30}")
    for v, res in verdicts.items():
        print(f"  {v:<12}" + "   ".join(f"{n}: {'PASS' if ok else 'FAIL'}" for n, ok in res.items()))
    sys.exit(0 if all(ok for r in verdicts.values() for ok in r.values()) else 1)


if __name__ == "__main__":
    main()
