"""attention_backward_softmax_slow vs attention_backward_softmax: correctness + speed.
Env: HEADER_DIR = dir containing custom_attention_kernels.cuh, BUILD_DIR = JIT build cache."""
import itertools, os, sys
import torch
from torch.utils.cpp_extension import load

here = os.path.dirname(os.path.abspath(__file__))
hdr = os.environ.get("HEADER_DIR", os.path.join(here, "..", "..", "hepattn", "src", "hepattn", "models"))
bd = os.environ.get("BUILD_DIR"); bd and os.makedirs(bd, exist_ok=True)
ext = load("softmax_bwd_test", [os.path.join(here, "softmax_bwd_test.cu")], extra_include_paths=[hdr],
           extra_cuda_cflags=["-O3"], build_directory=bd, verbose=True)
dev = "cuda"


def make(B, H, Q, Dh, dtype, noncontig):
    A = torch.randn(B, H, Q, Dh, device=dev, dtype=dtype)
    # dA as (B,Q,H,Dh).transpose(1,2) like Attention.separate_heads, or contiguous
    dA = torch.randn(B, Q, H, Dh, device=dev, dtype=dtype).transpose(1, 2) if noncontig else torch.randn(B, H, Q, Dh, device=dev, dtype=dtype)
    return A, dA


def call(fast, A, dA):
    out = torch.full(A.shape[:3], float("nan"), device=dev, dtype=torch.float32)
    ext.run(fast, A, dA, out)
    return out


def timeit(fn, iters=200):
    for _ in range(10): fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


torch.manual_seed(0)
n_ok = n_all = 0
for Dh, dtype, noncontig in itertools.product((4, 8, 16, 32), (torch.float32, torch.bfloat16), (False, True)):
    fails = []
    for B, H, Q in ((1, 1, 1), (2, 4, 37), (2, 4, 211), (1, 16, 1536), (4, 16, 513), (1, 16, 100003)):
        A, dA = make(B, H, Q, Dh, dtype, noncontig)
        ref = (A.double() * dA.double()).sum(-1).float()
        slow, fast = call(False, A, dA), call(True, A, dA)
        n_all += 1
        e_slow = (slow - ref).abs().max().item(); e_fast = (fast - ref).abs().max().item()
        tol = 1e-4 * max(1.0, ref.abs().max().item())
        ok = torch.isfinite(slow).all() and torch.isfinite(fast).all() and e_slow <= tol and e_fast <= tol
        n_ok += bool(ok)
        if not ok: fails.append(f"    FAIL B={B} H={H} Q={Q}: slow err {e_slow:.2e}, fast err {e_fast:.2e}, fast-vs-slow {(fast - slow).abs().max().item():.2e}")
    print(f"{'PASS' if not fails else 'FAIL'}  Dh={Dh:<3d} {str(dtype).split('.')[-1]:<9} {'noncontig dA' if noncontig else 'contig dA'}")
    print("\n".join(fails))
print(f"\n{n_ok}/{n_all} passed\n")

print("speed (ms per launch, noncontig dA like the real call):")
print(f"{'Dh':>3}{'dtype':>10}{'B,H,Q':>16}{'slow ms':>10}{'fast ms':>10}{'speedup':>9}")
for Dh, dtype in itertools.product((8, 16, 4, 32), (torch.bfloat16, torch.float32)):
    for B, H, Q in ((1, 16, 1536), (4, 16, 512), (1, 16, 32768)):
        A, dA = make(B, H, Q, Dh, dtype, True)
        ts = timeit(lambda: call(False, A, dA)); tf = timeit(lambda: call(True, A, dA))
        print(f"{Dh:>3}{str(dtype).split('.')[-1]:>10}{f'{B},{H},{Q}':>16}{ts:>10.4f}{tf:>10.4f}{ts / tf:>8.2f}x")
sys.exit(0 if n_ok == n_all else 1)
