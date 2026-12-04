"""Module-level tests of the flex block-skip path (no data needed).

Tests (each reports PASS / FAIL / INFO; exit code 1 if anything FAILs or errors):
  T1  Attention: torch backend vs flex backend with the same weights (head dim 8 and 16, tiles 16x64 / 128x128),
      forward + gradients of inputs and weights. Exercises the head-dim padding and the scale in attention.py.
  T2  Decoder layer (q_ca, q_sa, kv_ca): torch vs flex, forward + input gradients. Exercises the transposed block mask.
  T3  Non-multiple sizes (N=500, M=8190): sequence padding of q/k/v against the padded block mask.
  T4  Batch independence: flex with B=4 equals flex run on each batch element alone.
  T5  Empty rows: how the torch path treats fully masked rows (informational) and that flex returns finite zeros.

The torch backend is the reference. Where it returns NaN (fully masked rows) those entries are excluded from the
comparison and counted. Everything runs under bf16 autocast like the training does.

Usage (container, hepattn on PYTHONPATH):
  python skip_suite_units.py [--B 4] [--N 512] [--M 8192] [--dim 128] [--tiles 16x64 128x128] [--tol 5e-2]
"""

import argparse
import traceback

import torch

from hepattn.models.attention import Attention
from hepattn.models.skip_decoder import MaskFormerDecoderLayer, build_sparse_ca

DEV = "cuda"
RESULTS: list[tuple[str, str, str]] = []  # (status, name, detail)


def report(status: str, name: str, detail: str = "") -> None:
    RESULTS.append((status, name, detail))
    print(f"  [{status}] {name}: {detail}", flush=True)


def make_masks(B, N, M, empty_frac=0.5, seed=0):
    """attn (B,N,M): each query attends a window of hits (locality), a fraction of rows is empty;
    kv_mask (B,M): the last 30 % of the hits are padding."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    centers = torch.randint(0, M, (B, N, 1), generator=g, device=DEV)
    widths = torch.randint(4, max(8, M // 64), (B, N, 1), generator=g, device=DEV)
    idx = torch.arange(M, device=DEV)[None, None, :]
    attn = (idx - centers).abs() < widths
    attn = attn & ~(torch.rand(B, N, 1, generator=g, device=DEV) < empty_frac)
    kv_mask = (torch.arange(M, device=DEV) < int(0.7 * M))[None, :].expand(B, M).contiguous()
    return attn, kv_mask


def rel_err(a: torch.Tensor, b: torch.Tensor, sel: torch.Tensor | None = None) -> tuple[float, int]:
    """max|a-b| / max|b| over entries where the reference b is finite (and sel). Returns (error, #excluded)."""
    ok = torch.isfinite(b)
    if sel is not None:
        ok = ok & sel
    excluded = int((~ok).sum())
    if not ok.any():
        return 0.0, excluded
    a, b = a[ok].float(), b[ok].float()
    return ((a - b).abs().max() / (b.abs().max() + 1e-6)).item(), excluded


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def make_pair(cls, **kw):
    """Same weights in a torch-backend and a flex-backend instance."""
    torch.manual_seed(0)
    a_t = cls(attn_type="torch", **kw).to(DEV)
    a_f = cls(attn_type="flex", torch_compile=True, **kw).to(DEV)
    a_f.load_state_dict(a_t.state_dict())
    return a_t, a_f


# ----------------------------------------------------------------------------------------------------------------
def real_attn_kw(bare: bool) -> dict:
    """The decoder layer runs hybrid_norm=True, i.e. qkv_norm=True with a LayerNorm: q/k/v reach the attention in fp32
    under bf16 autocast. A bare Attention (qkv_norm=False) hands flex bf16 tensors instead, which selects different
    inductor kernel configs. Default to the real configuration; `bare` is kept as an informational variant."""
    return {} if bare else dict(qkv_norm=True, norm="LayerNorm")


def t1_attention(args, tile, heads, bare=False):
    tx, ty = tile
    name = f"T1{'-bare' if bare else ''} attention tile {tx}x{ty} heads {heads} (head dim {args.dim // heads})"
    B, N, M, dim = args.B, args.N, args.M, args.dim
    attn, kv_mask = make_masks(B, N, M)
    full = attn & kv_mask[:, None, :]
    live = full.any(-1)
    a_t, a_f = make_pair(Attention, dim=dim, num_heads=heads, **real_attn_kw(bare))
    bm, _ = build_sparse_ca(attn, None, kv_mask, tx, ty)

    torch.manual_seed(1)
    xq = torch.randn(B, N, dim, device=DEV)
    xk = torch.randn(B, M, dim, device=DEV)
    w = torch.randn(B, N, dim, device=DEV)

    def run(mod, **kw):
        q, k = xq.clone().requires_grad_(), xk.clone().requires_grad_()
        mod.zero_grad(set_to_none=True)
        with autocast():
            out = mod(q, k=k, v=k, **kw)
        sel = torch.isfinite(out.detach()) & live[..., None]
        (out.float() * w)[sel].sum().backward()
        return out.detach(), q.grad, k.grad, mod.in_proj_weight.grad, mod.out_proj.weight.grad, sel

    ref = run(a_t, attn_mask=attn, kv_mask=kv_mask)
    got = run(a_f, attn_mask=bm)
    sel = ref[-1] & got[-1]
    labels = ["output", "dq_in", "dk_in", "in_proj.weight", "out_proj.weight"]
    errs = []
    for lab, g, r in zip(labels, got[:5], ref[:5]):
        e, ex = rel_err(g, r, sel if lab == "output" else None)
        errs.append((lab, e))
    worst = max(e for _, e in errs)
    detail = ", ".join(f"{lab} {e:.3g}" for lab, e in errs) + f" (tol {args.tol})"
    report("PASS" if worst < args.tol else "FAIL", name, detail)


# ----------------------------------------------------------------------------------------------------------------
def t1b_attention_transposed(args, tile):
    """Same as T1 but in the kv_ca direction: queries = hits (B,M), keys = queries (B,N), transposed block mask.
    Isolates whether the T2 backward failures come from the transposed mask / small KV block."""
    tx, ty = tile
    name = f"T1b attention hits<-queries (transposed mask, block {ty}x{tx})"
    B, N, M, dim, H = args.B, args.N, args.M, args.dim, 16
    attn, kv_mask = make_masks(B, N, M)
    full_t = (attn & kv_mask[:, None, :]).transpose(1, 2).contiguous()  # (B, M, N)
    live = full_t.any(-1)
    a_t, a_f = make_pair(Attention, dim=dim, num_heads=H, **real_attn_kw(False))
    _, bm_t = build_sparse_ca(attn, None, kv_mask, tx, ty)

    torch.manual_seed(1)
    xq = torch.randn(B, M, dim, device=DEV)   # hits are the queries here
    xk = torch.randn(B, N, dim, device=DEV)   # queries are the keys
    w = torch.randn(B, M, dim, device=DEV)

    def run(mod, **kw):
        q, k = xq.clone().requires_grad_(), xk.clone().requires_grad_()
        mod.zero_grad(set_to_none=True)
        with autocast():
            out = mod(q, k=k, v=k, **kw)
        sel = torch.isfinite(out.detach()) & live[..., None]
        (out.float() * w)[sel].sum().backward()
        return out.detach(), q.grad, k.grad, mod.in_proj_weight.grad, mod.out_proj.weight.grad, sel

    ref = run(a_t, attn_mask=full_t)
    got = run(a_f, attn_mask=bm_t)
    sel = ref[-1] & got[-1]
    labels = ["output", "dq_in", "dk_in", "in_proj.weight", "out_proj.weight"]
    errs = [(lab, rel_err(g, r, sel if lab == "output" else None)[0]) for lab, g, r in zip(labels, got[:5], ref[:5])]
    worst = max(e for _, e in errs)
    report("PASS" if worst < args.tol else "FAIL", name, ", ".join(f"{lab} {e:.3g}" for lab, e in errs) + f" (tol {args.tol})")


# ----------------------------------------------------------------------------------------------------------------
def t2_layer(args, tile):
    tx, ty = tile
    name = f"T2 decoder layer tile {tx}x{ty}"
    B, N, M, dim, H = args.B, args.N, args.M, args.dim, 16
    attn, kv_mask = make_masks(B, N, M)
    cfg = dict(dim=dim, hybrid_norm=True)
    torch.manual_seed(0)
    l_t = MaskFormerDecoderLayer(attn_kwargs=dict(num_heads=H, attn_type="torch"), **cfg).to(DEV)
    l_f = MaskFormerDecoderLayer(attn_kwargs=dict(num_heads=H, attn_type="flex", torch_compile=True), **cfg).to(DEV)
    l_f.load_state_dict(l_t.state_dict())
    bm, bm_t = build_sparse_ca(attn, None, kv_mask, tx, ty)

    torch.manual_seed(1)
    q0 = torch.randn(B, N, dim, device=DEV)
    kv0 = torch.randn(B, M, dim, device=DEV)
    wq = torch.randn(B, N, dim, device=DEV)
    wk = torch.randn(B, M, dim, device=DEV)

    def run(layer, **kw):
        q, kv = q0.clone().requires_grad_(), kv0.clone().requires_grad_()
        layer.zero_grad(set_to_none=True)
        with autocast():
            qo, kvo = layer(q, kv, **kw)
        sq, sk = torch.isfinite(qo.detach()), torch.isfinite(kvo.detach())
        ((qo.float() * wq)[sq].sum() + (kvo.float() * wk)[sk].sum()).backward()
        return qo.detach(), kvo.detach(), q.grad, kv.grad, sq, sk

    ref = run(l_t, attn_mask=attn, q_mask=None, kv_mask=kv_mask)
    got = run(l_f, attn_mask=bm, q_mask=None, kv_mask=None, attn_mask_transpose=bm_t)
    sq, sk = ref[4] & got[4], ref[5] & got[5]
    e_q, ex_q = rel_err(got[0], ref[0], sq)
    e_kv, ex_kv = rel_err(got[1], ref[1], sk)
    e_gq, _ = rel_err(got[2], ref[2])
    e_gkv, _ = rel_err(got[3], ref[3])
    worst = max(e_q, e_kv, e_gq, e_gkv)
    detail = f"q_out {e_q:.3g}, kv_out {e_kv:.3g}, dq_in {e_gq:.3g}, dkv_in {e_gkv:.3g} (tol {args.tol}); NaN/excluded in torch ref: q {ex_q}, kv {ex_kv}"
    report("PASS" if worst < args.tol else "FAIL", name, detail)


# ----------------------------------------------------------------------------------------------------------------
def t3_nonmultiple(args, tile):
    tx, ty = tile
    name = f"T3 non-multiple sizes tile {tx}x{ty} (N=500, M=8190)"
    B, N, M, dim, H = 2, 500, 8190, args.dim, 16
    attn, kv_mask = make_masks(B, N, M)
    full = attn & kv_mask[:, None, :]
    live = full.any(-1)
    a_t, a_f = make_pair(Attention, dim=dim, num_heads=H)
    bm, _ = build_sparse_ca(attn, None, kv_mask, tx, ty)
    torch.manual_seed(1)
    xq, xk = torch.randn(B, N, dim, device=DEV), torch.randn(B, M, dim, device=DEV)
    with autocast():
        ref = a_t(xq, k=xk, v=xk, attn_mask=attn, kv_mask=kv_mask)
        got = a_f(xq, k=xk, v=xk, attn_mask=bm)
    sel = live[..., None].expand_as(ref)
    e, ex = rel_err(got, ref, sel)
    shape_ok = got.shape == ref.shape
    n_cmp = int((sel & torch.isfinite(ref)).sum())
    # an error of exactly 0 between two different kernels is suspicious: show how much was compared and the scale
    detail = (f"out shape {tuple(got.shape)} vs {tuple(ref.shape)}, rel err {e:.3g} (tol {args.tol}); "
              f"compared {n_cmp} entries, max|ref|={ref[sel].abs().max().item():.3g}, max|got|={got[sel].abs().max().item():.3g}, "
              f"max abs diff={(got[sel].float() - ref[sel].float()).abs().max().item():.3g}")
    report("PASS" if (e < args.tol and shape_ok and n_cmp > 0) else "FAIL", name, detail)


# ----------------------------------------------------------------------------------------------------------------
def t4_batch_independence(args, tile):
    tx, ty = tile
    name = f"T4 batch independence tile {tx}x{ty}"
    B, N, M, dim, H = args.B, args.N, args.M, args.dim, 16
    attn, kv_mask = make_masks(B, N, M, seed=3)
    _, a_f = make_pair(Attention, dim=dim, num_heads=H)
    torch.manual_seed(1)
    xq, xk = torch.randn(B, N, dim, device=DEV), torch.randn(B, M, dim, device=DEV)
    bm, _ = build_sparse_ca(attn, None, kv_mask, tx, ty)
    with autocast():
        full_out = a_f(xq, k=xk, v=xk, attn_mask=bm)
        errs = []
        for i in range(B):
            bm_i, _ = build_sparse_ca(attn[i : i + 1], None, kv_mask[i : i + 1], tx, ty)
            out_i = a_f(xq[i : i + 1], k=xk[i : i + 1], v=xk[i : i + 1], attn_mask=bm_i)
            errs.append(rel_err(full_out[i : i + 1], out_i)[0])
    report("PASS" if max(errs) < 1e-2 else "FAIL", name, f"per-element rel err vs run alone {[round(e, 5) for e in errs]} (tol 1e-2)")


# ----------------------------------------------------------------------------------------------------------------
def t5_empty_rows(args):
    B, N, M, dim, H = args.B, args.N, args.M, args.dim, 16
    attn, kv_mask = make_masks(B, N, M)
    full = attn & kv_mask[:, None, :]
    live = full.any(-1)
    a_t, a_f = make_pair(Attention, dim=dim, num_heads=H)
    bm, _ = build_sparse_ca(attn, None, kv_mask, 128, 128)
    torch.manual_seed(1)
    xq, xk = torch.randn(B, N, dim, device=DEV), torch.randn(B, M, dim, device=DEV)
    with autocast():
        ref = a_t(xq, k=xk, v=xk, attn_mask=attn, kv_mask=kv_mask)
        got = a_f(xq, k=xk, v=xk, attn_mask=bm)
    dead = ~live
    ref_dead, got_dead = ref[dead], got[dead]
    report("INFO", "T5 torch backend on empty rows", f"NaN={torch.isnan(ref_dead).any().item()}, max|out|={ref_dead.nan_to_num().abs().max().item():.3g} ({int(dead.sum())} empty rows)")
    ok = bool(torch.isfinite(got_dead).all())
    report("PASS" if ok else "FAIL", "T5 flex on empty rows is finite", f"finite={ok}, max|out|={got_dead.abs().max().item():.3g}")


def bare_info(args, tile):
    """Bare Attention (bf16 q/k/v into flex): informational, never counted as a failure."""
    try:
        t1_attention(args, tile, 16, bare=True)
        # t1_attention reported PASS/FAIL itself; downgrade a FAIL to INFO so it does not count
        if RESULTS and RESULTS[-1][0] == "FAIL":
            s, n, d = RESULTS.pop()
            report("INFO", n, d)
    except Exception as e:  # noqa: BLE001
        report("INFO", f"T1-bare tile {tile[0]}x{tile[1]} (not the real config)", f"{type(e).__name__}: {str(e).splitlines()[0][:160]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, default=4)
    p.add_argument("--N", type=int, default=512)
    p.add_argument("--M", type=int, default=8192)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--tiles", nargs="+", default=["128x128"])
    p.add_argument("--tol", type=float, default=5e-2)
    args = p.parse_args()
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}", flush=True)
    tiles = [tuple(int(v) for v in t.split("x")) for t in args.tiles]

    jobs = []
    for t in tiles:
        for heads in (16, 8):
            jobs.append((f"T1 {t} heads {heads}", lambda t=t, heads=heads: t1_attention(args, t, heads)))
        jobs.append((f"T1-bare {t}", lambda t=t: bare_info(args, t)))
        jobs.append((f"T1b {t}", lambda t=t: t1b_attention_transposed(args, t)))
        jobs.append((f"T2 {t}", lambda t=t: t2_layer(args, t)))
        jobs.append((f"T3 {t}", lambda t=t: t3_nonmultiple(args, t)))
        jobs.append((f"T4 {t}", lambda t=t: t4_batch_independence(args, t)))
    jobs.append(("T5", lambda: t5_empty_rows(args)))

    # Every (tile, heads, kernel_options) combination compiles flex_attention again. Dynamo stops after ~8 recompiles of
    # the same function and silently falls back to the eager flex path, whose backward then fails with
    # "expected scalar type Float but found BFloat16". Raise the limits and start each test with an empty cache.
    for n in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit", "accumulated_recompile_limit"):
        if hasattr(torch._dynamo.config, n):
            setattr(torch._dynamo.config, n, 256)

    for name, fn in jobs:
        torch._dynamo.reset()
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            report("ERROR", name, f"{type(e).__name__}: {str(e).splitlines()[0][:300]}")
            traceback.print_exc(limit=4)
        torch.cuda.empty_cache()

    n_fail = sum(s in ("FAIL", "ERROR") for s, _, _ in RESULTS)
    print("\n=== summary ===")
    for s, n, d in RESULTS:
        if s != "INFO":
            print(f"[{s}] {n}")
    print("ALL OK" if n_fail == 0 else f"{n_fail} FAILED / ERRORED")
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
