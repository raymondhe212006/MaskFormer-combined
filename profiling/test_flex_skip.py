"""Standalone checks for the flex block-skip decoder path (hepattn.models.skip_decoder.build_sparse_ca).

For each (tile sizes, head dim) combination it checks, on a synthetic sparse mask with locality, padded hits and
fully masked (empty) query rows:
  A. NaN check:   forward + backward through compiled flex_attention with the block mask, loss over ALL rows.
  B. Correctness: flex vs. fp32 torch SDPA on the live rows only (forward output and dq, dk, dv).
  C. The same for the transposed direction (hits <- queries, the kv_ca call) with the transposed block mask.
  D. Non-multiple sizes (N, M not multiples of the tile): reports whether build_sparse_ca's padding breaks flex
     (the block mask is built for the padded length, q/k/v are not padded).

Usage (inside the container, hepattn on PYTHONPATH):
  python test_flex_skip.py [--B 4] [--N 512] [--M 8192] [--heads 16] [--head-dims 8 16] [--tiles 128x128 16x64]
                           [--empty-frac 0.5] [--no-compile]
Exit code 1 if any check fails or errors.
"""

import argparse
import traceback

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention

from hepattn.models.skip_decoder import build_sparse_ca


def make_masks(B, N, M, empty_frac, device, seed=0):
    """attn_mask (B,N,M) with locality (each query attends a window of hits), a fraction of empty rows, and
    kv_mask (B,M) marking the last 30 % of the hits as padding."""
    g = torch.Generator(device=device).manual_seed(seed)
    centers = torch.randint(0, M, (B, N, 1), generator=g, device=device)
    widths = torch.randint(4, max(8, M // 64), (B, N, 1), generator=g, device=device)
    idx = torch.arange(M, device=device)[None, None, :]
    attn = (idx - centers).abs() < widths
    dead = torch.rand(B, N, 1, generator=g, device=device) < empty_frac
    attn = attn & ~dead
    kv_mask = (torch.arange(M, device=device) < int(0.7 * M))[None, :].expand(B, M).contiguous()
    return attn, kv_mask


def rel_err(a, b):
    return ((a - b).abs().max() / (b.abs().max() + 1e-6)).item()


def check_direction(name, flex, block_mask, full, D, H, tol, device):
    """One attention call with queries = rows of `full` (B,Q,K). Returns list of (check, ok, detail)."""
    B, Q, K = full.shape
    res = []
    torch.manual_seed(1)
    q0 = torch.randn(B, H, Q, D, device=device, dtype=torch.bfloat16)
    k0 = torch.randn(B, H, K, D, device=device, dtype=torch.bfloat16)
    v0 = torch.randn(B, H, K, D, device=device, dtype=torch.bfloat16)
    live = full.any(-1)  # (B,Q)

    # A. NaN check with the loss over ALL rows (empty rows included)
    q, k, v = (t.clone().requires_grad_() for t in (q0, k0, v0))
    out = flex(q, k, v, block_mask=block_mask)
    out.float().sum().backward()
    out_rows = out.transpose(1, 2)  # (B,Q,H,D)
    fwd_nan = torch.isnan(out).any().item()
    fwd_nan_empty = torch.isnan(out_rows[~live]).any().item() if (~live).any() else False
    grad_nan = [torch.isnan(t.grad).any().item() for t in (q, k, v)]
    empty_absmax = out_rows[~live].abs().max().item() if (~live).any() else 0.0
    res.append((f"{name} A forward finite", not fwd_nan, f"NaN anywhere={fwd_nan}, NaN on empty rows={fwd_nan_empty}"))
    res.append((f"{name} A grads finite", not any(grad_nan), f"NaN in dq,dk,dv={grad_nan}"))
    res.append((f"{name} A empty rows are 0", empty_absmax == 0.0, f"max |out| on empty rows={empty_absmax:.3g} (informational)"))

    # B. correctness on live rows against fp32 SDPA; empty rows are set to attend everywhere in the reference
    #    and excluded from the loss on both sides
    w = torch.randn(B, Q, H, D, device=device)
    q, k, v = (t.clone().requires_grad_() for t in (q0, k0, v0))
    out = flex(q, k, v, block_mask=block_mask)
    (out.transpose(1, 2).float() * w)[live].sum().backward()

    qr, kr, vr = (t.float().clone().requires_grad_() for t in (q0, k0, v0))
    ref_mask = full.clone()
    ref_mask[~live] = True
    out_r = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=ref_mask[:, None])
    (out_r.transpose(1, 2) * w)[live].sum().backward()

    e_out = rel_err(out.transpose(1, 2).float()[live], out_r.transpose(1, 2)[live])
    e_g = [rel_err(a.grad.float(), b.grad) for a, b in ((q, qr), (k, kr), (v, vr))]
    res.append((f"{name} B output vs torch", e_out < tol, f"rel err {e_out:.3g} (tol {tol})"))
    res.append((f"{name} B dq,dk,dv vs torch", max(e_g) < tol, f"rel err {[round(e, 4) for e in e_g]} (tol {tol})"))
    return res


def run_case(tile, D, args, device, flex):
    tx, ty = tile
    B, N, M, H = args.B, args.N, args.M, args.heads
    attn, kv_mask = make_masks(B, N, M, args.empty_frac, device)
    full = attn & kv_mask[:, None, :]
    live = full.any(-1)
    print(f"  mask: {full.float().mean().item():.3%} dense, {(~live).float().mean().item():.1%} empty rows")

    bm, bm_t = build_sparse_ca(attn, None, kv_mask, tx, ty)
    res = check_direction("q<-hits ", flex, bm, full, D, H, args.tol, device)
    res += check_direction("hits<-q ", flex, bm_t, full.transpose(1, 2).contiguous(), D, H, args.tol, device)
    return res


def run_nonmultiple(tile, D, args, device, flex):
    """N, M not multiples of the tile: does the padding in build_sparse_ca work with unpadded q/k/v?"""
    tx, ty = tile
    B, H = 2, args.heads
    N, M = 500, 8190
    attn, kv_mask = make_masks(B, N, M, args.empty_frac, device)
    bm, _ = build_sparse_ca(attn, None, kv_mask, tx, ty)
    q = torch.randn(B, H, N, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, H, M, D, device=device, dtype=torch.bfloat16)
    out = flex(q, k, k, block_mask=bm)
    return [("non-multiple N,M runs", True, f"out shape {tuple(out.shape)} (block mask Q_LEN/KV_LEN = {bm.shape[2]}/{bm.shape[3]})")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, default=4)
    p.add_argument("--N", type=int, default=512)
    p.add_argument("--M", type=int, default=8192)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--head-dims", type=int, nargs="+", default=[8, 16])
    p.add_argument("--tiles", nargs="+", default=["128x128", "16x64"])
    p.add_argument("--empty-frac", type=float, default=0.5)
    p.add_argument("--tol", type=float, default=3e-2)
    p.add_argument("--no-compile", action="store_true")
    args = p.parse_args()

    device = "cuda"
    print(f"torch {torch.__version__}, device {torch.cuda.get_device_name(0)}")
    flex = flex_attention if args.no_compile else torch.compile(flex_attention, dynamic=True)

    failed = 0
    for t in args.tiles:
        tile = tuple(int(x) for x in t.split("x"))
        for D in args.head_dims:
            print(f"\n=== tile {tile[0]}x{tile[1]}, head dim {D}, B={args.B} N={args.N} M={args.M} H={args.heads} ===")
            for fn in (run_case, run_nonmultiple):
                try:
                    for name, ok, detail in fn(tile, D, args, device, flex):
                        informational = "informational" in detail
                        status = "INFO" if informational else ("PASS" if ok else "FAIL")
                        failed += (not ok) and not informational
                        print(f"  [{status}] {name}: {detail}")
                except Exception as e:  # noqa: BLE001
                    failed += 1
                    print(f"  [ERROR] {fn.__name__}: {type(e).__name__}: {str(e).splitlines()[0][:300]}")
                    traceback.print_exc(limit=3)
    print(f"\n{'ALL OK' if failed == 0 else f'{failed} check(s) failed or errored'}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
