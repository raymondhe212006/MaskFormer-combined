"""Memory-limit + speed sweep of the custom attention kernel at the pu decoder shape.

pu decoder cross-attention (toy_rechit_pu.yaml): 1536 queries x 65536 padded nodes, 16 heads, mask ~25% True.
Per (head_dim, dtype) the batch size is doubled until the first OOM; for every batch size both calls of a decoder layer
are run fwd+bwd with the custom kernel:
  q_ca   queries <- nodes   q (B,H,1536,Dh)   k,v (B,H,65536,Dh)   mask (B,1536,65536)
  kv_ca  nodes <- queries   q (B,H,65536,Dh)  k,v (B,H,1536,Dh)    mask = transposed view of the same tensor
q / k / v are (B, S, H, Dh) transposed to (B, H, S, Dh) (non-contiguous, as Attention.separate_heads makes them).

Reported per call: ms (mean fwd+bwd), peak MiB above the inputs (what the kernel + autograd add), and the total peak
MiB including the inputs and the shared mask. OOM = out of memory in that call.

    python pu_sweep.py [--dims 8,16,4,32] [--dtypes bf16,fp32] [--max-batch 256] [--heads 16] [--iters 5]
                       [--queries 1536] [--nodes 65536] [--density 0.25]
Env: CUSTOM_ATTN_PATH (default hepattn/.../custom_attention.py), CUSTOM_ATTN_BUILD_DIR.
"""
import argparse
import importlib.util
import os
import pathlib
import sys

import torch

DEFAULT = pathlib.Path(__file__).resolve().parents[2] / "hepattn" / "src" / "hepattn" / "models" / "custom_attention.py"
PATH = pathlib.Path(os.environ.get("CUSTOM_ATTN_PATH", DEFAULT))
spec = importlib.util.spec_from_file_location("custom_attention", PATH)
ca = importlib.util.module_from_spec(spec)
sys.modules["custom_attention"] = ca
spec.loader.exec_module(ca)

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}
MiB = 2**20
dev = "cuda"


def make_mask(B, Q, K, density):
    """(B, Q, K) bool, generated row-chunked so the float random numbers never take much memory."""
    mask = torch.empty(B, Q, K, dtype=torch.bool, device=dev)
    for b in range(B):
        for r in range(0, Q, 128):
            mask[b, r : r + 128] = torch.rand(min(128, Q - r), K, device=dev) < density
    mask[..., 0] = True
    return mask


def run_call(name, mask, B, H, Dh, Q, K, dtype, iters):
    """One decoder cross-attention call, fwd+bwd. Returns (ms, MiB above inputs, MiB total peak) or None on OOM."""
    torch.cuda.empty_cache()
    q = k = v = g = m = None
    try:
        mk = lambda n: torch.randn(B, n, H, Dh, device=dev, dtype=dtype).transpose(1, 2).requires_grad_()
        q, k, v = mk(Q), mk(K), mk(K)
        g = torch.randn(B, H, Q, Dh, device=dev, dtype=dtype)
        m = mask if name == "q_ca" else mask.transpose(-2, -1)

        def step():
            q.grad = k.grad = v.grad = None
            ca.custom_attention(q, k, v, mask=m).backward(g)

        step()  # warm-up (+ first-call build)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            step()
        e.record()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        return s.elapsed_time(e) / iters, (peak - base) / MiB, peak / MiB
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        q = k = v = g = m = None
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", default="8,16,4,32")
    ap.add_argument("--dtypes", default="bf16,fp32")
    ap.add_argument("--max-batch", type=int, default=256)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--queries", type=int, default=1536)
    ap.add_argument("--nodes", type=int, default=65536)
    ap.add_argument("--density", type=float, default=0.25)
    ap.add_argument("--iters", type=int, default=5)
    a = ap.parse_args()

    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(
        f"device: {torch.cuda.get_device_name()} ({total:.1f} GiB)  H={a.heads} Q={a.queries} N={a.nodes} "
        f"density={a.density:.0%}  module: {PATH}",
        flush=True,
    )
    dims = [int(x) for x in a.dims.split(",")]
    dtypes = a.dtypes.split(",")
    best = {}
    for dt in dtypes:
        for Dh in dims:
            print(f"\n== head_dim {Dh}  {dt}  (model dim {Dh * a.heads})")
            print(f"{'B':>4}{'mask MiB':>10} | {'q_ca ms':>9}{'MiB':>8}{'peak':>8} | {'kv_ca ms':>9}{'MiB':>8}{'peak':>8} | {'layer ms':>9}")
            B = 1
            best[(dt, Dh)] = 0
            while B <= a.max_batch:
                try:
                    mask = make_mask(B, a.queries, a.nodes, a.density)
                except torch.cuda.OutOfMemoryError:
                    print(f"{B:>4}  OOM building the mask", flush=True)
                    break
                res = {}
                for n in ("q_ca", "kv_ca"):
                    Q, K = (a.queries, a.nodes) if n == "q_ca" else (a.nodes, a.queries)
                    res[n] = run_call(n, mask, B, a.heads, Dh, Q, K, DTYPES[dt], a.iters)
                fmt = lambda r: f"{'OOM':>9}{'-':>8}{'-':>8}" if r is None else f"{r[0]:>9.2f}{r[1]:>8.0f}{r[2]:>8.0f}"
                layer = "-" if None in res.values() else f"{res['q_ca'][0] + res['kv_ca'][0]:.2f}"
                print(f"{B:>4}{mask.numel() / MiB:>10.0f} | {fmt(res['q_ca'])} | {fmt(res['kv_ca'])} | {layer:>9}", flush=True)
                del mask
                torch.cuda.empty_cache()
                if None in res.values():
                    break
                best[(dt, Dh)] = B
                B *= 2

    print("\n== largest power-of-two batch that fits (fwd+bwd, q_ca and kv_ca)")
    print(f"{'head_dim':>9}" + "".join(f"{dt:>8}" for dt in dtypes))
    for Dh in dims:
        print(f"{Dh:>9}" + "".join(f"{best[(dt, Dh)]:>8}" for dt in dtypes))


if __name__ == "__main__":
    assert torch.cuda.is_available(), "needs a GPU"
    main()
