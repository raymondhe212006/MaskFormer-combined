"""Custom CUDA masked attention for the MaskFormer decoder.

Why a custom kernel
-------------------
The decoder cross-attentions are very lopsided and have a tiny head dim:

    q_ca  : N=~150 queries  <- M=thousands of hits   (few rows, very long keys)
    kv_ca : M hits          <- N=~150 queries        (many rows, short keys)

with head_dim = dim / num_heads = 64 / 16 = 4 and a boolean (B, N, M) mask (transposed, so
non-contiguous, for kv_ca). Tensor cores are useless at head_dim 4, and the SDPA
efficient-attention path pads head_dim to 8 and turns the bool mask into a float bias.

This kernel is a FlashAttention-style (online softmax, no N x M score matrix in memory) kernel
using plain FMAs:

* one *owner* (a query row in forward / dQ, a key row in dK/dV) per thread ("split" = 1), or per
  warp ("split" = 32) where the 32 lanes stride over the other axis and are combined with warp
  shuffles. Split 32 is picked automatically when there are few owners (q_ca), split 1 when
  there are many (kv_ca). Override with `split=` to tune.
* the bool mask is read directly through its strides (any layout, incl. transposed / expanded),
  optionally together with q_mask / kv_mask padding vectors (True = valid).
* backward is two kernels (dQ, and dK/dV) so no atomics are needed.
* accumulation is fp32; inputs/outputs may be fp32, fp16 or bf16.
* a query row with no visible key outputs 0 (and gets zero gradient).

Supported: head_dim in {4, 8, 16, 32}, CUDA tensors. Anything else falls back to
`reference_attention` (pure torch).

The kernels live in custom_attention_kernels.cuh + custom_attention_host.cu (bindings in custom_attention_binding.cpp) and are
JIT-compiled on first use and needs `nvcc` (a CUDA *devel* image) plus ninja.
Set CUSTOM_ATTN_BUILD_DIR to keep the build cache across container runs and
CUSTOM_ATTN_VERBOSE=1 to see the compiler output.
"""

import os
from pathlib import Path

import torch
from torch import Tensor

SUPPORTED_HEAD_DIMS = (4, 8, 16, 32)
_HERE = Path(__file__).resolve().parent

_ext_module = None


def _ext():
    """Build (first call only) and return the compiled extension."""
    global _ext_module
    if _ext_module is None:
        from torch.utils.cpp_extension import load

        build_dir = Path(os.environ.get("CUSTOM_ATTN_BUILD_DIR", Path.home() / ".cache" / "hepattn_custom_attention"))
        build_dir.mkdir(parents=True, exist_ok=True)
        _ext_module = load(
            name="hepattn_custom_attention",
            sources=[str(_HERE / "custom_attention_binding.cpp"), str(_HERE / "custom_attention_host.cu")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            build_directory=str(build_dir),
            verbose=bool(int(os.environ.get("CUSTOM_ATTN_VERBOSE", "0"))),
        )
    return _ext_module


def _normalize_mask(mask: Tensor | None, B: int, Q: int, K: int) -> Tensor | None:
    """(B, Q, K) / (B, 1, Q, K) / broadcastable bool mask -> (B, Q, K) *view* (strides preserved)."""
    if mask is None:
        return None
    if mask.dim() == 4:
        assert mask.shape[1] == 1, "per-head masks are not supported"
        mask = mask[:, 0]
    return mask.expand(B, Q, K)


def reference_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor | None = None,
    q_mask: Tensor | None = None,
    kv_mask: Tensor | None = None,
    scale: float | None = None,
) -> Tensor:
    """Pure torch version with the same semantics (also the fallback). Inputs are (B, H, N, Dh).

    Rows with no visible key give 0 (and zero gradient) rather than NaN.
    """
    B, _, Q, Dh = q.shape
    K = k.shape[-2]
    scale = Dh**-0.5 if scale is None else scale
    cd = torch.float64 if q.dtype == torch.float64 else torch.float32
    s = torch.matmul(q.to(cd), k.to(cd).transpose(-1, -2)) * scale

    vis = _normalize_mask(mask, B, Q, K)
    if q_mask is not None:
        qm = q_mask.unsqueeze(-1)
        vis = qm if vis is None else vis & qm
    if kv_mask is not None:
        km = kv_mask.unsqueeze(-2)
        vis = km if vis is None else vis & km
    if vis is None:
        return torch.matmul(torch.softmax(s, dim=-1), v.to(cd)).to(q.dtype)

    vis = vis.expand(B, Q, K).unsqueeze(1)
    empty = ~vis.any(-1, keepdim=True)
    s = s.masked_fill(~vis, float("-inf")).masked_fill(empty, 0.0)
    p = torch.softmax(s, dim=-1).masked_fill(empty, 0.0)
    return torch.matmul(p, v.to(cd)).to(q.dtype)


class _CustomAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, q_valid, kv_valid, scale, split):
        out, lse =  _ext().attn_fwd(q.float(), k.float(), v.float(), mask, q_valid, kv_valid, scale, split)
        ctx.save_for_backward(q, k, v, out, lse, mask, q_valid, kv_valid)
        ctx.scale, ctx.split = scale, split
        return out.to(q.dtype)

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, mask, q_valid, kv_valid = ctx.saved_tensors
        dout = dout.contiguous()
        delta = (dout.float() * out.float()).sum(-1)  # (B, H, Q)
        dq, dk, dv = _ext().attn_bwd(q, k, v, dout, lse, delta, mask, q_valid, kv_valid, ctx.scale, ctx.split)
        return dq, dk, dv, None, None, None, None, None


@torch.compiler.disable
def custom_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor | None = None,
    q_mask: Tensor | None = None,
    kv_mask: Tensor | None = None,
    scale: float | None = None,
    split: int = 0,
) -> Tensor:
    """Masked multi-head attention with a custom CUDA kernel.

    Args:
        q: (B, H, Q, Dh) queries (any strides, e.g. the transposed view from `separate_heads`).
        k, v: (B, H, K, Dh) keys / values.
        mask: bool (B, Q, K) (or (B, 1, Q, K)); True = may attend. May be non-contiguous.
        q_mask: bool (B, Q); True = valid query. Invalid rows output 0.
        kv_mask: bool (B, K); True = valid key.
        scale: softmax scale, default Dh ** -0.5.
        split: 0 = auto, 1 = thread per row, 32 = warp per row (tuning knob).

    Returns:
        (B, H, Q, Dh) in q.dtype.
    """
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    usable = q.is_cuda and q.shape[-1] in SUPPORTED_HEAD_DIMS and q.dtype in (torch.float32, torch.float16, torch.bfloat16)
    if not usable:
        return reference_attention(q, k, v, mask, q_mask, kv_mask, scale)

    B, _, Q, _ = q.shape
    K = k.shape[-2]
    mask = _normalize_mask(mask, B, Q, K)
    q_valid = q_mask.contiguous() if q_mask is not None else None
    kv_valid = kv_mask.contiguous() if kv_mask is not None else None
    return _CustomAttention.apply(q, k, v, mask, q_valid, kv_valid, scale, split)
