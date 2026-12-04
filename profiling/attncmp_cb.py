"""Compare the custom CUDA attention kernel against flex / SDPA-efficient / SDPA-math on REAL decoder inputs.

During one training step (real events, real model, bf16-mixed) the q/k/v, masks and upstream gradient of every decoder
cross-attention (q_ca: queries <- hits, kv_ca: hits <- queries) are captured. After the step each captured call is
replayed through every backend (fwd + bwd with the captured gradient) and compared to an exact float64 reference.

Backends (ATTNCMP_BACKENDS, comma separated):
  custom         custom_attention(mask, q_mask, kv_mask)  - what attn_type 'custom' passes (separate padding masks)
  custom_merged  custom_attention(merged mask)            - same kernel, padding folded into the bool mask
  custom_bf16    custom with q/k/v rounded to bf16 first; its reference is computed on the same rounded q/k/v/dout
  custom_bf16_fp32delta
                 experiment: bf16 inputs and bf16 output like custom_bf16, but backward builds delta from an fp32 copy of
                 out (second forward; its time / memory are not meaningful). Same kernel, no kernel file changed.
  efficient      SDPA EFFICIENT_ATTENTION only, merged mask (attn_type 'torch')
  math           SDPA MATH only (materialises the score matrix; may OOM on pu)
  flex           compiled flex_attention with build_sparse_ca's 128x128 BlockMask, mask prebuilt (kernel only)
  flex+bm        same, but the BlockMask is built inside every call (time + memory include build_sparse_ca, which
                 builds the mask and its transpose; the skip decoder does this once per layer for q_ca and kv_ca)
Also printed per call: "bm build" = build_sparse_ca alone. The summary gives per-backend time / peak memory, and per-layer
totals (q_ca + kv_ca) where "flex, bm once/layer" = flex q_ca + flex kv_ca + one build, i.e. what the skip decoder pays.

Memory (MiB) = peak allocated during fwd+bwd minus what was allocated before (inputs, masks and dout already exist).
math is skipped when its score matrices would clearly not fit in free GPU memory.

Env:
  ATTNCMP_EXT       path of the prebuilt extension .so (profiling/build_custom_attn.py); must be set
  ATTNCMP_BATCH     capture on this batch index (default 0); training stops after it
  ATTNCMP_LAYERS    "all" or e.g. "0,3"
  ATTNCMP_CKPT      load these weights first (state_dict, strict=False)
  ATTNCMP_ITERS     timing iterations (0 = no timing; default 3)
  ATTNCMP_TOL       max relative error for PASS (default 2e-2, bf16 inputs)
  ATTNCMP_CALLS     which decoder attentions to capture (default "q_ca,kv_ca"; add q_sa for self-attention)
  ATTNCMP_JSON      also write errors, time and memory of every call to this file
"""
import importlib.util
import json
import os
import sys
import traceback

import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import Callback
from torch.nn.attention import SDPBackend, sdpa_kernel

ALL_BACKENDS = ("custom", "custom_bf16", "custom_bf16_fp32delta", "custom_merged", "efficient", "flex", "flex+bm", "math")


# ---------------------------------------------------------------- reference (exact, float64, row-chunked)
@torch.no_grad()
def reference(q, k, v, vis, g, scale):
    """vis (B, Q, K) bool or None. Rows with no visible key output 0 / get zero gradient. Returns out, dq, dk, dv."""
    B, H, Q, D = q.shape
    K = k.shape[2]
    qd, kd, vd, gd = (t.double() for t in (q, k, v, g))
    out = torch.zeros(B, H, Q, D, dtype=torch.float64, device=q.device)
    dq = torch.zeros_like(out)
    dk = torch.zeros(B, H, K, D, dtype=torch.float64, device=q.device)
    dv = torch.zeros_like(dk)
    c = max(1, (1 << 25) // (B * H * K))
    for s in range(0, Q, c):
        e = min(Q, s + c)
        sc = qd[:, :, s:e] @ kd.transpose(-1, -2) * scale  # B H c K
        if vis is not None:
            m = vis[:, None, s:e, :]
            live = m.any(-1, keepdim=True)
            sc = sc.masked_fill(~m, float("-inf")).masked_fill(~live, 0.0)
            p = torch.softmax(sc, -1) * live
        else:
            p = torch.softmax(sc, -1)
        o = p @ vd
        out[:, :, s:e] = o
        gc = gd[:, :, s:e]
        ds = p * (gc @ vd.transpose(-1, -2) - (gc * o).sum(-1, keepdim=True))
        dq[:, :, s:e] = ds @ kd * scale
        dk += ds.transpose(-1, -2) @ qd[:, :, s:e] * scale
        dv += p.transpose(-1, -2) @ gc
        del sc, p, o, ds
    return out, dq, dk, dv


# ---------------------------------------------------------------- backends
import torch._dynamo  # noqa: E402

for _name in ("recompile_limit", "cache_size_limit"):
    if hasattr(torch._dynamo.config, _name):
        setattr(torch._dynamo.config, _name, 64)
_flex = None


def _sdpa(q, k, v, merged, scale, backend):
    D = q.shape[-1]
    pad = (-D) % 8
    if pad:
        q, k, v = (F.pad(t, (0, pad)) for t in (q, k, v))
    m = merged.contiguous() if merged is not None else None
    with sdpa_kernel([backend]):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=scale)[..., :D]


def _flex_call(q, k, v, bm, scale):
    """As Attention.forward for attn_type='flex': head dim padded to 16, q/kv padded to the BlockMask size."""
    global _flex
    if _flex is None:
        from torch.nn.attention.flex_attention import flex_attention

        _flex = torch.compile(flex_attention, dynamic=True)
    D, N, M = q.shape[-1], q.shape[-2], k.shape[-2]
    d_pad = (-D) % 16
    n_pad, m_pad = (bm.shape[2] - N, bm.shape[3] - M) if bm is not None else (0, 0)
    q = F.pad(q, (0, d_pad, 0, n_pad))
    k = F.pad(k, (0, d_pad, 0, m_pad))
    v = F.pad(v, (0, d_pad, 0, m_pad))
    return _flex(q, k, v, block_mask=bm, scale=scale)[..., :N, :D]


class _Fp32Delta(torch.autograd.Function):
    """custom_attention's autograd function with one change: delta = dout . out uses out before bf16 rounding."""

    @staticmethod
    def forward(ctx, q, k, v, ca, mask, qm, km, scale):
        ext = ca._ext()
        out, lse = ext.attn_fwd(q, k, v, mask, qm, km, scale, 0)
        # the kernel accumulates in fp32 either way, so running it on the same values as fp32 gives out before rounding
        out32 = ext.attn_fwd(q.float(), k.float(), v.float(), mask, qm, km, scale, 0)[0]
        ctx.save_for_backward(q, k, v, out32, lse, mask, qm, km)
        ctx.ca, ctx.scale = ca, scale
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out32, lse, mask, qm, km = ctx.saved_tensors
        dout = dout.contiguous()
        delta = (dout.float() * out32).sum(-1)
        dq, dk, dv = ctx.ca._ext().attn_bwd(q, k, v, dout, lse, delta, mask, qm, km, ctx.scale, 0)
        return dq, dk, dv, None, None, None, None, None


def _fp32_delta(q, k, v, ca, raw, qm, km, scale):
    mask = ca._normalize_mask(raw, q.shape[0], q.shape[2], k.shape[2])
    qm, km = (m.contiguous() if m is not None else None for m in (qm, km))
    return _Fp32Delta.apply(q.bfloat16(), k.bfloat16(), v.bfloat16(), ca, mask, qm, km, float(scale))


def make_fns(rec, ca):
    raw, qm, km, merged, scale = rec["raw"], rec["q_mask"], rec["kv_mask"], rec["merged"], rec["scale"]
    bm_box = {}

    def flex(q, k, v):
        if "bm" not in bm_box:
            bm_box["bm"] = build_bm(rec)
        return _flex_call(q, k, v, bm_box["bm"], scale)

    def flex_bm(q, k, v):
        return _flex_call(q, k, v, build_bm(rec), scale)

    return {
        "flex+bm": flex_bm,
        "custom": lambda q, k, v: ca.custom_attention(q, k, v, mask=raw, q_mask=qm, kv_mask=km, scale=scale),
        "custom_bf16": lambda q, k, v: ca.custom_attention(q.bfloat16(), k.bfloat16(), v.bfloat16(), mask=raw, q_mask=qm, kv_mask=km, scale=scale),
        "custom_bf16_fp32delta": lambda q, k, v: _fp32_delta(q, k, v, ca, raw, qm, km, scale),
        "custom_merged": lambda q, k, v: ca.custom_attention(q, k, v, mask=merged, scale=scale),
        "efficient": lambda q, k, v: _sdpa(q, k, v, merged, scale, SDPBackend.EFFICIENT_ATTENTION),
        "math": lambda q, k, v: _sdpa(q, k, v, merged, scale, SDPBackend.MATH),
        "flex": flex,
    }


def build_bm(rec):
    """build_sparse_ca exactly as the skip decoder calls it (builds the mask and its transpose); returns the first."""
    from hepattn.models.skip_decoder import build_sparse_ca

    if rec["raw"] is None:
        return None
    return build_sparse_ca(rec["raw"], rec["q_mask"], rec["kv_mask"], 128, 128)[0]


def measure(fn, iters):
    """Mean ms and peak MiB above the starting allocation of fn() (no autograd)."""
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters, (torch.cuda.max_memory_allocated() - base) / 2**20


def math_too_big(rec):
    """MATH keeps scores, probabilities and their grads (~4 fp32 B*H*Q*K tensors); skip if that exceeds free memory."""
    B, H, Q, _ = rec["q"].shape
    need = 4 * B * H * Q * rec["k"].shape[2] * 4
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    return need > 0.8 * free, need / 2**30, free / 2**30


def leaves(rec):
    # clone() keeps the strides, so q/k/v stay the non-contiguous (B, H, S, Dh) views the model produces
    return [rec[n].detach().clone().requires_grad_() for n in ("q", "k", "v")]


def run_once(fn, rec):
    q, k, v = leaves(rec)
    out = fn(q, k, v)
    out.backward(rec["g"].to(out.dtype))
    return out.detach(), q.grad, k.grad, v.grad


def timeit(fn, rec, iters):
    q, k, v = leaves(rec)
    g = rec["g"]

    def step():
        q.grad = k.grad = v.grad = None
        out = fn(q, k, v)
        out.backward(g.to(out.dtype))  # out is bf16 for SDPA under autocast

    step()
    q.grad = k.grad = v.grad = None  # the baseline must not contain the warm-up gradients
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        step()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters, (torch.cuda.max_memory_allocated() - base) / 2**20


def rel_err(a, ref, rows=None):
    """max |a - ref| / max |ref|, over rows (B, Q) bool if given; nan if a is non-finite there."""
    a = a.double()
    if rows is not None:
        sel = rows[:, None, :, None].expand_as(ref)
        a, ref = a[sel], ref[sel]
    if a.numel() == 0:
        return 0.0
    if not torch.isfinite(a).all():
        return float("nan")
    return ((a - ref).abs().max() / ref.abs().max().clamp(min=1e-12)).item()


# ---------------------------------------------------------------- callback
class AttnCompare(Callback):
    def __init__(self):
        self.batch = int(os.environ.get("ATTNCMP_BATCH", "0"))
        lay = os.environ.get("ATTNCMP_LAYERS", "all")
        self.layers = None if lay == "all" else {int(x) for x in lay.split(",")}
        self.backends = [b for b in os.environ.get("ATTNCMP_BACKENDS", ",".join(ALL_BACKENDS)).split(",") if b]
        bad = set(self.backends) - set(ALL_BACKENDS)
        assert not bad, f"unknown backends {bad}; choose from {ALL_BACKENDS}"
        self.iters = int(os.environ.get("ATTNCMP_ITERS", "3"))
        self.tol = float(os.environ.get("ATTNCMP_TOL", "2e-2"))
        self.armed = False
        self.records: dict[str, dict] = {}
        self.pending: dict[str, tuple] = {}
        self.ca = None

    # -- setup
    def _load_ext(self):
        import hepattn.models.custom_attention as ca

        path = os.environ["ATTNCMP_EXT"]
        name = os.path.splitext(os.path.basename(path))[0]
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ca._ext_module = mod  # custom_attention() now calls this build instead of JIT-compiling custom_attention_kernels.cu
        self.ca = ca
        print(f"[AttnCompare] custom kernel extension: {path}", flush=True)

    def on_train_start(self, trainer, pl_module):
        from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

        trainer.callbacks = [cb for cb in trainer.callbacks if not isinstance(cb, (EarlyStopping, ModelCheckpoint))]
        ckpt = os.environ.get("ATTNCMP_CKPT")
        if ckpt:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
            try:
                print(f"[AttnCompare] loaded {ckpt}: {pl_module.load_state_dict(state, strict=False)}", flush=True)
            except RuntimeError as exc:
                print(f"[AttnCompare] could NOT load {ckpt} (wrong config?), using the initial weights:\n{exc}", flush=True)
        self._load_ext()

        from hepattn.models.attention import Attention

        dec = pl_module.model.decoder
        dec._compiled_call_impl = None  # eager decoder: the capture wrappers must not be traced
        # dense-mask torch backend everywhere in the decoder, so the cross-attentions receive plain bool masks
        for m in dec.modules():
            if isinstance(m, Attention):
                m.set_backend("torch", torch_compile=False)
        dec.attn_type = "torch"
        for i, layer in enumerate(dec.decoder_layers):
            layer.attn_type = "torch"
            if self.layers is not None and i not in self.layers:
                continue
            for name in os.environ.get("ATTNCMP_CALLS", "q_ca,kv_ca").split(","):
                wrapper = getattr(layer, name, None)
                attn = getattr(wrapper, "fn", None)
                if isinstance(attn, Attention):
                    self._wrap(f"layer {i} {name}", attn)
        print(f"[AttnCompare] decoder switched to the torch backend; capturing batch {self.batch}; backends {self.backends}", flush=True)

    def _wrap(self, key, attn):
        def pre(module, args, kwargs):
            if self.armed:
                self.pending[key] = (kwargs.get("attn_mask"), kwargs.get("q_mask"), kwargs.get("kv_mask"))

        attn.register_forward_pre_hook(pre, with_kwargs=True)
        orig = attn.attn

        def capture(q, k, v, attn_mask=None, scale=None, **kw):
            out = orig(q, k, v, attn_mask=attn_mask, scale=scale, **kw)
            if self.armed and key in self.pending:
                raw, qm, km = self.pending.pop(key)
                D = attn.head_dim
                rec = {
                    "q": q[..., :D].detach().clone(), "k": k[..., :D].detach().clone(), "v": v[..., :D].detach().clone(),
                    "raw": raw.detach() if raw is not None else None,
                    "q_mask": qm.detach().contiguous() if qm is not None else None,
                    "kv_mask": km.detach().contiguous() if km is not None else None,
                    "merged": attn_mask.detach() if attn_mask is not None else None,  # (B, 1, Q, K), what SDPA got
                    "scale": D**-0.5 if scale is None else scale,
                }
                self.records[key] = rec
                if out.requires_grad:
                    out.register_hook(lambda gr: rec.__setitem__("g", gr[..., :D].detach().clone()))
            return out

        attn.attn = capture

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        pl_module.model.decoder._compiled_call_impl = None
        self.armed = batch_idx == self.batch
        self.records, self.pending = {}, {}

    # -- comparison
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.armed:
            return
        self.armed = False
        trainer.should_stop = True
        torch.cuda.empty_cache()
        print(f"\n[AttnCompare] {len(self.records)} cross-attention calls captured at batch {batch_idx}; "
              f"device {torch.cuda.get_device_name()}; PASS = finite and every rel. error <= {self.tol:g}", flush=True)
        summary = {b: {"pass": 0, "n": 0, "worst": None} for b in self.backends}
        self.perf = {}  # call key -> backend (or "bm build") -> (ms, MiB)
        self.results = {}  # call key -> backend -> correctness
        # Replay under the same autocast as training (precision: bf16-mixed). The captured q/k/v are float32 (the qkv norm
        # outputs float32), but F.scaled_dot_product_attention is autocast to bf16 in training, so without this the SDPA
        # backends would run in fp32 here and be much slower than in training. Custom and flex have no autocast rule.
        ac = os.environ.get("ATTNCMP_AUTOCAST", "1") != "0"
        print(f"[AttnCompare] replay under torch.autocast(bf16): {ac}  (ATTNCMP_AUTOCAST=0 for plain fp32)", flush=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
            for key in sorted(self.records, key=lambda s: (int(s.split()[1]), s)):
                rec = self.records.pop(key)
                self.perf[key] = {}
                self.results[key] = {}
                try:
                    self.compare(key, rec, summary)
                except Exception:
                    traceback.print_exc()
                del rec
                torch.cuda.empty_cache()
        self.print_summary(summary)

    def write_json(self):
        path = os.environ.get("ATTNCMP_JSON")
        if not path:
            return
        calls = {k: {b: dict(r, **dict(zip(("ms", "mib"), self.perf[k].get(b, (None, None))))) for b, r in v.items()}
                 for k, v in self.results.items()}
        for k, row in self.perf.items():
            if "bm build" in row and k in calls:
                calls[k]["bm build"] = dict(zip(("ms", "mib"), row["bm build"]))
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"tol": self.tol, "backends": self.backends, "calls": calls}, f, indent=1)

    def print_summary(self, summary):
        self.write_json()
        print("\n[AttnCompare] correctness over all captured calls")
        print(f"  {'backend':<15}{'passed':>10}{'worst rel err':>16}")
        for b, s in summary.items():
            w = "-" if s["worst"] is None else f"{s['worst']:.2e}"
            frac = f"{s['pass']}/{s['n']}"
            print(f"  {b:<15}{frac:>10}{w:>16}")
        if not self.iters:
            sys.stdout.flush()
            return

        def cell(r, w=10):
            return f"{'-':>{w}}{'-':>9}" if r is None else f"{r[0]:>{w}.2f}{r[1]:>9.0f}"

        cols = list(self.backends) + (["bm build"] if any(b.startswith("flex") for b in self.backends) else [])
        print("\n[AttnCompare] time (ms, fwd+bwd) / peak memory (MiB above inputs) per call")
        print(f"  {'call':<16}" + "".join(f"{c + ' ms':>10}{'MiB':>9}" for c in cols))
        for key, row in self.perf.items():
            print(f"  {key:<16}" + "".join(cell(row.get(c)) for c in cols))

        # Per layer: q_ca + kv_ca (ms summed, MiB = max of the two calls). "flex, bm once" adds ONE build_sparse_ca per
        # layer, which is what the skip decoder pays (it builds the mask and its transpose together for both calls).
        layers = sorted({int(k.split()[1]) for k in self.perf})
        lcols = [b for b in self.backends if b != "flex+bm"] + (["once"] if "flex" in self.backends else [])
        name = lambda c: "flex+bm once/layer" if c == "once" else c
        print("\n[AttnCompare] per decoder layer: q_ca + kv_ca (ms summed, MiB = max of the two calls)")
        print(f"  {'layer':<8}" + "".join(f"{name(c) + ' ms':>{24 if c == 'once' else 10}}{'MiB':>9}" for c in lcols))
        tot = {c: [0.0, 0.0, True] for c in lcols}
        for li in layers:
            rows = [self.perf.get(f"layer {li} q_ca", {}), self.perf.get(f"layer {li} kv_ca", {})]
            line = f"  {li:<8}"
            for c in lcols:
                w = 24 if c == "once" else 10
                if c == "once":
                    parts = [r.get("flex") for r in rows] + [rows[0].get("bm build") or rows[1].get("bm build")]
                else:
                    parts = [r.get(c) for r in rows]
                if any(p is None for p in parts):
                    line += cell(None, w)
                    tot[c][2] = False
                    continue
                r = (sum(p[0] for p in parts), max(p[1] for p in parts))
                tot[c][0] += r[0]
                tot[c][1] = max(tot[c][1], r[1])
                line += cell(r, w)
            print(line)
        print(f"  {'all':<8}" + "".join(cell(tuple(tot[c][:2]) if tot[c][2] else None, 24 if c == "once" else 10) for c in lcols))
        sys.stdout.flush()

    @torch.no_grad()
    def compare(self, key, rec, summary):
        q = rec["q"]
        B, H, Q, D = q.shape
        K = rec["k"].shape[2]
        if "g" not in rec:  # output did not require grad: use a random upstream gradient
            rec["g"] = torch.randn_like(q)
        vis = rec["merged"][:, 0] if rec["merged"] is not None else None
        live = vis.any(-1) if vis is not None else torch.ones(B, Q, dtype=torch.bool, device=q.device)
        dens = vis.float().mean().item() if vis is not None else 1.0
        print(f"\n{key}: B={B} H={H} Q={Q} K={K} Dh={D} {str(q.dtype).split('.')[-1]}  "
              f"q stride {tuple(q.stride())}  mask {'(none)' if rec['raw'] is None else ('transposed view' if not rec['raw'].is_contiguous() else 'contiguous')}  "
              f"density {dens:.3%}  rows with no visible key {(~live).float().mean().item():.1%}  "
              f"q_mask {'yes' if rec['q_mask'] is not None else 'no'}  kv_mask {'yes' if rec['kv_mask'] is not None else 'no'}")
        ref = reference(q, rec["k"], rec["v"], vis, rec["g"], rec["scale"])
        hdr = f"  {'backend':<15}{'out':>10}{'dq':>10}{'dk':>10}{'dv':>10}{'nonfinite':>11}{'|out| empty':>13}"
        if self.iters:
            hdr += f"{'ms':>10}{'MiB':>9}"
        print(hdr + "   (rel. errors vs float64; out/dq on rows with >= 1 visible key)")
        fns = make_fns(rec, self.ca)
        ref16 = None
        if any("bf16" in b for b in self.backends):
            r16 = lambda t: t.bfloat16().float()
            ref16 = reference(r16(q), r16(rec["k"]), r16(rec["v"]), vis, r16(rec["g"]), rec["scale"])
        for b in self.backends:
            line = f"  {b:<15}"
            s = summary[b]
            if b == "math":
                big, need, free = math_too_big(rec)
                if big:
                    print(line + f"  SKIPPED: needs ~{need:.1f} GiB for scores/probs + grads, ~{free:.1f} GiB free", flush=True)
                    continue
            s["n"] += 1
            try:
                with torch.enable_grad():
                    out, dq, dk, dv = run_once(fns[b], rec)
                want = ref16 if "bf16" in b else ref
                errs = (rel_err(out, want[0], live), rel_err(dq, want[1], live), rel_err(dk, want[2]), rel_err(dv, want[3]))
                nonfin = sum(int((~torch.isfinite(t)).sum()) for t in (out, dq, dk, dv))
                empty = ~live
                e_out = out[empty[:, None, :, None].expand_as(out)].float()
                e_txt = "-" if e_out.numel() == 0 else (f"{e_out.abs().max().item():.1e}" if torch.isfinite(e_out).all() else "NaN")
                line += "".join(f"{x:>10.2e}" for x in errs) + f"{nonfin:>11d}{e_txt:>13}"
                ok = nonfin == 0 and all(x <= self.tol for x in errs)
                self.results[key][b] = {"errs": list(errs), "nonfinite": nonfin, "ok": ok}
                worst = max(errs)  # nan if any error is nan
                del out, dq, dk, dv
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self.results[key][b] = {"ok": False, "error": "OOM"}
                print(line + f"{'OOM':>10}", flush=True)
                continue
            except Exception as exc:
                self.results[key][b] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
                print(line + f"  ERROR {type(exc).__name__}: {str(exc).splitlines()[0][:120]}", flush=True)
                continue
            if self.iters:
                try:
                    with torch.enable_grad():
                        t, mem = timeit(fns[b], rec, self.iters)
                    self.perf[key][b] = (t, mem)
                    line += f"{t:>10.2f}{mem:>9.0f}"
                except torch.cuda.OutOfMemoryError:
                    line += f"{'OOM':>10}{'OOM':>9}"
                torch.cuda.empty_cache()
            print(line + ("" if ok else "   FAIL"), flush=True)
            s["pass"] += ok
            prev = s["worst"]
            s["worst"] = worst if prev is None or worst != worst else (prev if prev != prev else max(prev, worst))
        if self.iters and rec["raw"] is not None and any(b.startswith("flex") for b in self.backends):
            try:
                t, mem = measure(lambda: build_bm(rec), self.iters)
                self.perf[key]["bm build"] = (t, mem)
                print(f"  {'bm build':<15}{'build_sparse_ca alone (mask + transposed mask), no fwd/bwd':<64}{t:>10.2f}{mem:>9.0f}", flush=True)
            except torch.cuda.OutOfMemoryError:
                print(f"  {'bm build':<15}OOM", flush=True)
            torch.cuda.empty_cache()
        del ref, ref16
