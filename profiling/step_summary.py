"""Side-by-side summary of full-step time and memory per attention backend (used by run_step_cmp.ps1).

Reads profiling/out/step_<variant>_<backend>_time.txt (time_cb.TimeCheckpoints) and step_<variant>_<backend>_mem.txt (mem_cb.MemCheckpoints),
uses the LAST recorded block of each, and prints:
  time:   whole step, decoder (fwd + bwd), everything else, and the decoder's cross/self attention
  memory: step peak, and where it is reached (before the decoder / in the decoder / loss / backward)

    python step_summary.py <out_dir> <variant> backend1 backend2 ...
"""
import re
import sys
from pathlib import Path


def last_block(text, marker):
    parts = text.split(marker)
    return marker + parts[-1] if len(parts) > 1 else ""


def parse_time(path):
    block = last_block(Path(path).read_text(encoding="utf-8", errors="replace"), "[TimeCheckpoints]")
    d = {"step": float(re.search(r"step ([\d.]+) ms", block).group(1))}
    for key, label in (("forward", "forward"), ("loss", "loss"), ("backward", "backward"), ("optim", "grad clip + optimizer step")):
        d[key] = float(re.search(rf"^{re.escape(label)}\s+([\d.]+) ms", block, re.M).group(1))
    mods = {}
    for m in re.finditer(r"^\s*(module: .+?|decoder L\d .+?)\s{2,}([\d.]+)\s+([\d.]+|n/a)", block, re.M):
        mods[m.group(1).strip()] = (float(m.group(2)), float(m.group(3)) if m.group(3) != "n/a" else 0.0)

    def tot(pattern):
        rows = [v for k, v in mods.items() if re.search(pattern, k)]
        return sum(r[0] for r in rows), sum(r[1] for r in rows)

    d["enc"] = mods.get("module: encoder", (0, 0))
    d["dec"] = mods.get("module: decoder", (0, 0))
    d["q_ca"], d["kv_ca"], d["q_sa"] = tot(r"q_ca"), tot(r"kv_ca"), tot(r"q_sa")
    return d


def parse_mem(path):
    block = last_block(Path(path).read_text(encoding="utf-8", errors="replace"), "[MemCheckpoints]")
    rows = []
    for m in re.finditer(r"^(.+?)\s+(-?[\d.]+) GiB\s+([+-][\d.]+)\s+([\d.]+) GiB", block, re.M):
        rows.append((m.group(1).strip(), float(m.group(2)), float(m.group(4))))
    peak = lambda sel: max((r[2] for r in rows if sel(r[0])), default=0.0)
    enc = next(r for r in rows if r[0] == "encoder done")
    dec_rows = [r for r in rows if re.match(r"L\d (q_ca|kv_ca|layer done)", r[0])]
    return {
        "step_peak": max(r[2] for r in rows),
        "pre_dec": peak(lambda n: n in ("step start (weights + batch)", "encoder done")),
        "decoder": peak(lambda n: re.match(r"L\d", n) is not None),
        "tasks": peak(lambda n: n.startswith("task") or n == "full forward done"),
        "loss": peak(lambda n: n == "loss done"),
        "backward": peak(lambda n: n in ("before backward", "after backward")),
        "enc_alloc": enc[1],
        "dec_growth": (dec_rows[-1][1] - enc[1]) if dec_rows else 0.0,
        "attn_spike": max((r[2] - rows[i - 1][1] for i, r in enumerate(rows) if i and re.match(r"L\d (q_ca|kv_ca)", r[0])), default=0.0),
    }


def parse_attn(path):
    """attnstat_cb rows -> per kind (q_ca, kv_ca, q_sa): mean per call of each column, and per-step sums of kernel fwd+bwd ms."""
    cols = ("mod_ms", "mod_kept", "mod_peak", "f_ms", "f_kept", "f_peak", "b_ms", "b_peak")
    rows = [ln.split("	") for ln in Path(path).read_text().splitlines() if ln.strip()]
    nsteps = len({r[0] for r in rows})
    d = {}
    for kind in ("q_ca", "kv_ca", "q_sa"):
        sel = [r for r in rows if r[1].endswith(kind)]
        for i, c in enumerate(cols):
            d[kind, c] = sum(float(r[2 + i]) for r in sel) / len(sel)
        d[kind, "kernel_ms_step"] = sum(float(r[5]) + float(r[8]) for r in sel) / nsteps
        d[kind, "kernel_kept_step"] = sum(float(r[6]) for r in sel) / nsteps
    prep = [r for r in rows if r[1].startswith("prep:")]  # mask building done before the kernel (flex: build_sparse_ca, torch: merge_masks)
    d["prep_ms_step"] = sum(float(r[2]) for r in prep) / nsteps
    d["prep_kept_step"] = sum(float(r[3]) for r in prep) / nsteps
    d["prep_peak"] = max((float(r[4]) for r in prep), default=0.0)
    return d


def main():
    out, variant, backends = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    T, M, A = {}, {}, {}
    for b in backends:
        try:
            T[b] = parse_time(out / f"step_{variant}_{b}_time.txt")
        except Exception as e:  # noqa: BLE001
            print(f"[{b}] could not read time results: {e}")
        try:
            M[b] = parse_mem(out / f"step_{variant}_{b}_mem.txt")
        except Exception as e:  # noqa: BLE001
            print(f"[{b}] could not read memory results: {e}")

        try:
            A[b] = parse_attn(out / f"step_{variant}_{b}_attn.txt")
        except Exception as e:  # noqa: BLE001
            print(f"[{b}] could not read attention stats: {e}")

    def table(title, rows, data, fmt):
        bs = [b for b in backends if b in data]
        print(f"\n{title}")
        print(f"{'':<46}" + "".join(f"{b:>12}" for b in bs))
        for label, fn in rows:
            print(f"{label:<46}" + "".join(f"{fmt(fn(data[b])):>12}" for b in bs))

    ms = lambda x: f"{x:.1f}"
    gib = lambda x: f"{x:.2f}"
    table(
        "TIME per training step, ms (eager, GPU synced around every stage)",
        [
            ("whole step", lambda d: d["step"]),
            ("  decoder, forward + backward", lambda d: d["dec"][0] + d["dec"][1]),
            ("    of which q_ca (fwd + bwd, 4 layers)", lambda d: d["q_ca"][0] + d["q_ca"][1]),
            ("    of which kv_ca (fwd + bwd)", lambda d: d["kv_ca"][0] + d["kv_ca"][1]),
            ("    of which q_sa (fwd + bwd)", lambda d: d["q_sa"][0] + d["q_sa"][1]),
            ("  everything else (encoder, loss, optimizer, ...)", lambda d: d["step"] - d["dec"][0] - d["dec"][1]),
            ("    encoder, forward + backward", lambda d: d["enc"][0] + d["enc"][1]),
            ("    loss", lambda d: d["loss"]),
            ("    grad clip + optimizer step", lambda d: d["optim"]),
            ("forward / backward (whole model)", lambda d: f"{d['forward']:.0f}/{d['backward']:.0f}"),
        ],
        T,
        lambda x: x if isinstance(x, str) else ms(x),
    )
    table(
        "MEMORY per training step, GiB (peak allocated within each part)",
        [
            ("step peak", lambda d: d["step_peak"]),
            ("  before the decoder (weights, batch, encoder)", lambda d: d["pre_dec"]),
            ("  during decoder layers (forward)", lambda d: d["decoder"]),
            ("  during task heads / end of forward", lambda d: d["tasks"]),
            ("  loss", lambda d: d["loss"]),
            ("  backward", lambda d: d["backward"]),
            ("kept after the encoder (non-decoder)", lambda d: d["enc_alloc"]),
            ("kept by the decoder forward (activations)", lambda d: d["dec_growth"]),
            ("transient spike inside q_ca / kv_ca", lambda d: d["attn_spike"]),
        ],
        M,
        gib,
    )
    ar = []
    for kind, label in (("q_ca", "q_ca  queries<-nodes"), ("kv_ca", "kv_ca nodes<-queries"), ("q_sa", "q_sa  query self-attn")):
        ar += [
            (f"{label}: fwd ms", lambda d, k=kind: d[k, "f_ms"]),
            (f"{label}: bwd ms", lambda d, k=kind: d[k, "b_ms"]),
            (f"{label}: kept MiB (saved for bwd + out)", lambda d, k=kind: d[k, "f_kept"]),
            (f"{label}: fwd peak MiB", lambda d, k=kind: d[k, "f_peak"]),
            (f"{label}: bwd peak MiB", lambda d, k=kind: d[k, "b_peak"]),
        ]
    ar += [
        ("ALL kernels, 4 layers: fwd+bwd ms / step", lambda d: sum(d[k, "kernel_ms_step"] for k in ("q_ca", "kv_ca", "q_sa"))),
        ("ALL kernels, 4 layers: kept GiB / step", lambda d: sum(d[k, "kernel_kept_step"] for k in ("q_ca", "kv_ca", "q_sa")) / 1024),
    ]
    kern_ms = lambda d: sum(d[k, "kernel_ms_step"] for k in ("q_ca", "kv_ca", "q_sa"))
    kern_kept = lambda d: sum(d[k, "kernel_kept_step"] for k in ("q_ca", "kv_ca", "q_sa")) / 1024
    ar += [
        ("mask prep before the kernel: ms / step (flex build_sparse_ca, torch merge_masks)", lambda d: d["prep_ms_step"]),
        ("mask prep: kept GiB / step", lambda d: d["prep_kept_step"] / 1024),
        ("mask prep: peak MiB, worst call", lambda d: d["prep_peak"]),
        ("KERNEL + MASK PREP, 4 layers: fwd+bwd ms / step", lambda d: kern_ms(d) + d["prep_ms_step"]),
        ("KERNEL + MASK PREP, 4 layers: kept GiB / step", lambda d: kern_kept(d) + d["prep_kept_step"] / 1024),
    ]
    fmt = lambda x: "nan" if x != x else (f"{x:.1f}" if x < 100 else f"{x:.0f}")
    table("ATTENTION KERNEL (custom | SDPA efficient | flex_attention) per call in the real decoder, then mask prep and kernel + prep totals; excludes projections", ar, A, fmt)
    mr = [(f"{kind}: module peak MiB (proj + attn + out_proj)", lambda d, k=kind: d[k, "mod_peak"]) for kind in ("q_ca", "kv_ca")]
    table("for reference, the whole Attention module (includes qkv/out projections, and dense-mask prep for torch)", mr, A, fmt)
    if T and "torch" in T:
        print("\nflex BlockMask build and the dense mask for torch are made outside the kernel call, so they are not in the kernel rows.")
    if "torch" in T:
        print("\nspeed vs torch (efficient), whole step / decoder:")
        for b in backends:
            if b in T and b != "torch":
                dd = lambda d: d["dec"][0] + d["dec"][1]
                print(f"  {b:<8} step {T['torch']['step'] / T[b]['step']:.2f}x   decoder {dd(T['torch']) / dd(T[b]):.2f}x  (>1 = faster than torch)")


if __name__ == "__main__":
    main()
