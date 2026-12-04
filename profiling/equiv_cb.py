"""Full-model equivalence of the custom CUDA attention kernel vs SDPA efficient (used by run_custom_vs_efficient.ps1).

On real training batches, with the SAME weights, the whole model (forward + loss + backward, bf16 autocast as in
training, no optimizer step) is run with every decoder attention (q_ca, kv_ca, q_sa) set to:

  efficient       SDPA EFFICIENT_ATTENTION only (no silent MATH fallback)          <- the baseline
  efficient_rerun the same again: run-to-run determinism
  efficient_fp32  SDPA efficient with the attention itself in fp32: how far bf16 rounding inside SDPA alone moves the
                  results. This is the yardstick for custom (which accumulates in fp32).
  custom          the custom CUDA kernel
  custom_bf16in   the custom kernel with q/k/v rounded to bf16 first (bf16 in and out, what SDPA gets under autocast).
                  Compared with `efficient` against the same limits; reported, not part of the verdict.
  efficient_dec32 / custom_dec32
                  control: decoder and task heads entirely in fp32 (no bf16 anywhere after the encoder). If the two
                  kernels compute the same thing, these two runs must agree closely; what remains between `custom` and
                  `efficient` is then bf16 precision.
  noise<i>_dec32  efficient_dec32 with random relative noise of size EQUIV_NOISE on every decoder attention output and
                  q/k/v gradient: how much the model moves under rounding-sized perturbations (the yardstick of the control)
  bug_dec32       efficient_dec32 with every attention output wrong by EQUIV_BUG (relative): a deliberate error the
                  control MUST flag. If it does not, the control is too loose to prove anything => INCONCLUSIVE.

Compared against `efficient`: total loss, every loss term, every forward output tensor (all layers; the boolean attention
masks as the fraction of flipped bits), and parameter gradients (per model part). A quantity passes if

  diff(custom, efficient) <= max(absolute tolerance, EQUIV_MARGIN * diff(efficient_fp32, efficient))

and everything is finite. Padding sentinels (|x| > 1e30, e.g. finfo.min on padded mask logits) must sit at the same
positions and are left out of the norms. In the fp32 control a quantity passes if

  diff(custom, efficient) <= max(CONTROL_TOL, EQUIV_MARGIN * rerun difference, EQUIV_NOISE_MARGIN * largest noise run)

(the count within the fixed CONTROL_TOL alone is reported too). Output tensors larger than EQUIV_MAX_ELEMS are compared on a fixed strided sample.

  flex            compiled flex_attention with the 128x128 BlockMask, which the SkipMaskFormerDecoder builds inside
                  the decoder forward (so its time and memory are part of the flex step). Configs with the plain
                  MaskFormerDecoder (pu, pufree_sec) run the skip decoder's forward on the same weights for this run.
                  Reported for speed / memory and loss only, not part of the verdict.

Matching check: the loss assigns queries to targets with Hungarian matching, so a rounding-sized change can flip a
near-tie and move loss terms and gradients by far more than the kernels differ. Every run records its own assignment;
custom and efficient_fp32 are then repeated with the assignment of `efficient` forced on them and compared with the same
limits. Reported next to the verdict, which stays on the unpinned runs.

Then efficient, custom and flex are timed (1 warm-up + EQUIV_ITERS iterations): time of forward / decoder forward / loss /
backward and peak GPU memory of each phase. The decoder is eager (torch.compile undone) for both, the encoder is left
as the config compiles it. Kernel-only time and memory come from attncmp_cb.py (second pass of the runner).

Env:
  EQUIV_EXT        prebuilt custom attention extension .so (required)
  EQUIV_JSON       output file (required)
  EQUIV_BATCHES    number of training batches to compare (default 2); the weights advance by one SDPA step in between
  EQUIV_ITERS      timed iterations per backend and batch (default 5; 0 = no time / memory measurement)
  EQUIV_CKPT       optional checkpoint to load first
  EQUIV_MARGIN     default 3
  EQUIV_FLEX       1 (default) = also run flex; 0 = skip it
  EQUIV_NOISE      relative size of the injected noise (default 1e-6, about what the two kernels differ by per call)
  EQUIV_NOISE_SEEDS  number of noise runs (default 3)
  EQUIV_NOISE_MARGIN  default 2
  EQUIV_BUG        relative size of the deliberate error (default 1e-3)
  EQUIV_TOL_LOSS   absolute floor, relative loss difference (default 1e-3)
  EQUIV_TOL_OUT    absolute floor, relative L2 difference of an output tensor (default 1e-2)
  EQUIV_TOL_MASK   absolute floor, fraction of flipped attention-mask bits (default 1e-3)
  EQUIV_TOL_GRAD   absolute floor, relative L2 difference of the gradients of a model part (default 2e-2)
  EQUIV_MAX_ELEMS  default 2000000
"""
import importlib.util
import json
import math
import os
import traceback

import torch
import torch._dynamo
from lightning.pytorch.callbacks import Callback
from torch.nn.attention import SDPBackend, sdpa_kernel

import hepattn.models.attention as attention_mod
from hepattn.models.attention import Attention

GiB = 2**30
TIMED = ("efficient", "custom")
USE_FLEX = os.environ.get("EQUIV_FLEX", "1") != "0"
CONTROL_TOL = {"loss": 1e-4, "out": 1e-3, "mask": 1e-4, "grad": 5e-3}
SENTINEL = 1e30
NOISE = float(os.environ.get("EQUIV_NOISE", "1e-6"))
NOISE_SEEDS = int(os.environ.get("EQUIV_NOISE_SEEDS", "3"))
NOISE_MARGIN = float(os.environ.get("EQUIV_NOISE_MARGIN", "2"))
BUG = float(os.environ.get("EQUIV_BUG", "1e-3"))


def env_f(name, default):
    return float(os.environ.get(name, default))


def walk(tree, prefix=""):
    """(path, tensor) for every tensor in a nested dict / list of outputs."""
    if isinstance(tree, torch.Tensor):
        yield prefix, tree
    elif isinstance(tree, dict):
        for k, v in tree.items():
            yield from walk(v, f"{prefix}/{k}" if prefix else str(k))
    elif isinstance(tree, (list, tuple)):
        for i, v in enumerate(tree):
            yield from walk(v, f"{prefix}/{i}")


def sample(t, max_elems):
    flat = t.detach().reshape(-1)
    if flat.numel() > max_elems:
        stride = flat.numel() // max_elems + 1
        stride += (stride % 2 == 0)  # odd stride: does not lock onto power-of-two dimensions
        flat = flat[::stride]
    if flat.is_floating_point():
        flat = flat.float()
    return flat.to("cpu", copy=True)


def tensor_diff(a, ref):
    """Floats: relative L2 over the entries finite in both (inf if the non-finite entries differ). Others: mismatch fraction."""
    if a.shape != ref.shape:
        return float("inf")
    if a.numel() == 0:
        return 0.0
    if not a.is_floating_point():
        return (a != ref).double().mean().item()
    # "ordinary" = finite and not a padding sentinel; everything else must match in position, kind and sign
    fa, fr = (torch.isfinite(t) & (t.abs() < SENTINEL) for t in (a, ref))
    if not (torch.equal(fa, fr) and torch.equal(torch.isnan(a), torch.isnan(ref)) and torch.equal(a[~fa].sign().nan_to_num(), ref[~fr].sign().nan_to_num())):
        return float("inf")
    if not fa.any():
        return 0.0
    d = (a[fa].double() - ref[fr].double()).norm().item()
    return d / max(ref[fr].double().norm().item(), 1e-12)


def part_of(name):
    for part in ("tasks", "encoder", "decoder", "input_nets"):  # task heads may be registered under decoder.tasks
        if f".{part}." in f".{name}.":
            return part
    return "other"


def grad_diffs(g, ref):
    """Per model part and "all": relative L2 difference and cosine similarity of the concatenated gradients."""
    acc = {}
    for name in ref:
        a, r = g[name].double(), ref[name].double()
        for key in (part_of(name), "all"):
            s = acc.setdefault(key, [0.0, 0.0, 0.0, 0.0])  # |a-r|^2, |r|^2, |a|^2, a.r
            s[0] += (a - r).pow(2).sum().item()
            s[1] += r.pow(2).sum().item()
            s[2] += a.pow(2).sum().item()
            s[3] += (a * r).sum().item()
    return {k: {"rel": math.sqrt(s[0] / max(s[1], 1e-30)), "cos": s[3] / max(math.sqrt(s[1] * s[2]), 1e-30)} for k, s in acc.items()}


class _JitterGrad(torch.autograd.Function):
    """Identity whose gradient gets relative random noise."""

    @staticmethod
    def forward(ctx, x, eps, gen):
        ctx.eps, ctx.gen = eps, gen
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * (1 + ctx.eps * torch.randn(g.shape, generator=ctx.gen, device=g.device)), None, None


class Equivalence(Callback):
    loss_scale = 1.0            # backward runs on loss * loss_scale, captured gradients are divided by it (fp16)

    def __init__(self):
        self.batches = int(os.environ.get("EQUIV_BATCHES", "2"))
        self.iters = int(os.environ.get("EQUIV_ITERS", "5"))
        self.margin = env_f("EQUIV_MARGIN", 3)
        self.tol = {"loss": env_f("EQUIV_TOL_LOSS", 1e-3), "out": env_f("EQUIV_TOL_OUT", 1e-2),
                    "mask": env_f("EQUIV_TOL_MASK", 1e-3), "grad": env_f("EQUIV_TOL_GRAD", 2e-2)}
        self.max_elems = int(os.environ.get("EQUIV_MAX_ELEMS", "2000000"))
        self.json_path = os.environ["EQUIV_JSON"]
        self.result = {"tolerances": self.tol, "margin": self.margin, "batches": [], "complete": False}

    # ---- setup ------------------------------------------------------------------------------
    def on_train_start(self, trainer, pl_module):
        from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

        trainer.callbacks = [cb for cb in trainer.callbacks if not isinstance(cb, (EarlyStopping, ModelCheckpoint))]
        ckpt = os.environ.get("EQUIV_CKPT")
        if ckpt:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
            print(f"[Equiv] loaded {ckpt}: {pl_module.load_state_dict(state, strict=False)}", flush=True)

        import hepattn.models.custom_attention as ca

        path = os.environ["EQUIV_EXT"]
        spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
        ca._ext_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ca._ext_module)
        print(f"[Equiv] custom kernel extension: {path}", flush=True)

        # Attention.forward allows [EFFICIENT, MATH] for the torch backend: allow only EFFICIENT, so that a fallback is an error
        attention_mod.sdpa_kernel = lambda _backends: sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])
        for name in ("recompile_limit", "cache_size_limit"):  # flex is compiled once per call shape
            if hasattr(torch._dynamo.config, name):
                setattr(torch._dynamo.config, name, 64)
        self._set_backend(pl_module, "efficient")
        self.result["device"] = torch.cuda.get_device_name()
        self.result["decoder"] = type(pl_module.model.decoder).__name__

    def _set_backend(self, pl_module, run):
        backend = "custom" if run.startswith("custom") else "flex" if run == "flex" else "torch"
        for m in (pl_module.model.decoder, *pl_module.model.tasks):
            m.__dict__.pop("forward", None)  # undo a previous fp32 control
            if run.endswith("_dec32"):
                m.forward = self._in_fp32(m.forward)
        dec = pl_module.model.decoder
        dec._compiled_call_impl = None  # eager decoder for every backend
        attns = [m for m in dec.modules() if isinstance(m, Attention)]
        assert attns, "no Attention modules in the decoder"
        if run == "flex":
            from hepattn.models.skip_decoder import SkipMaskFormerDecoder

            if not isinstance(dec, SkipMaskFormerDecoder):  # only the skip decoder's forward builds the BlockMask
                dec.forward = SkipMaskFormerDecoder.forward.__get__(dec)
        for m in attns:
            m.set_backend(backend, torch_compile=backend == "flex")
            if run == "efficient_fp32":
                m.attn = self._fp32(m.attn)
            if run == "custom_bf16in":
                m.attn = self._bf16_inputs(m.attn)
        if run.startswith("noise"):
            gen = torch.Generator("cuda").manual_seed(1000 + int(run[len("noise"):].split("_")[0]))
            for m in attns:
                m.attn = self._noisy(m.attn, NOISE, gen)
        if run == "bug_dec32":
            for m in attns:
                m.attn = self._wrong(m.attn, BUG)
        dec.attn_type = backend
        for layer in dec.decoder_layers:
            layer.attn_type = backend

    @staticmethod
    def _fp32(fn):
        def attn(q, k, v, **kwargs):
            with torch.autocast("cuda", enabled=False):
                return fn(q.float(), k.float(), v.float(), **kwargs)

        return attn

    @staticmethod
    def _bf16_inputs(fn):
        def attn(q, k, v, **kwargs):
            return fn(q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16), **kwargs)

        return attn

    @staticmethod
    def _noisy(fn, eps, gen):
        def attn(q, k, v, **kwargs):
            q, k, v = (_JitterGrad.apply(t, eps, gen) for t in (q, k, v))
            out = fn(q, k, v, **kwargs)
            return out * (1 + eps * torch.randn(out.shape, generator=gen, device=out.device))

        return attn

    @staticmethod
    def _wrong(fn, size):
        def attn(q, k, v, **kwargs):
            return fn(q, k, v, **kwargs) * (1 + size)

        return attn

    @staticmethod
    def _in_fp32(fn):
        def forward(x, *args, **kwargs):
            for key, value in list(x.items()):  # in place: callers rely on the same dict
                if isinstance(value, torch.Tensor) and value.is_floating_point():
                    x[key] = value.float()
            with torch.autocast("cuda", enabled=False):
                return fn(x, *args, **kwargs)

        return forward

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        pl_module.model.decoder._compiled_call_impl = None

    # ---- one forward + loss + backward ------------------------------------------------------
    def _step(self, pl_module, batch, capture=False, timing=None, pin=None):
        model = pl_module.model
        inputs, targets = batch
        pl_module.zero_grad(set_to_none=True)
        torch.manual_seed(1234)
        ev, peaks, handles = {}, {}, []

        def mark(name):
            if timing is not None:
                ev[name] = torch.cuda.Event(enable_timing=True)
                ev[name].record()

        def phase_end(name):
            if timing is not None:
                torch.cuda.synchronize()
                peaks[name] = torch.cuda.max_memory_allocated()
                torch.cuda.reset_peak_memory_stats()

        if timing is not None:
            handles = [model.decoder.register_forward_pre_hook(lambda *_: mark("dec0")),
                       model.decoder.register_forward_hook(lambda *_: mark("dec1"))]
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        captured, match = {}, {}
        if capture:  # record this run's assignment; with `pin`, the loss uses that one instead
            own_forward = model.matcher.forward

            def matcher_forward(costs, object_valid_mask=None, query_valid_mask=None):
                own = own_forward(costs, object_valid_mask, query_valid_mask)
                match["idx"] = own.detach().to("cpu", copy=True)
                match["n"] = object_valid_mask.sum(-1).to("cpu")
                return own if pin is None else pin.to(own.device)

            model.matcher.forward = matcher_forward
        try:
            with torch.enable_grad():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mark("t0")
                    outputs = model(dict(inputs))
                    mark("t1")
                    phase_end("forward")
                    if capture:  # before the loss: matching permutes the outputs in place
                        captured = {k: sample(t, self.max_elems) for k, t in walk(outputs)}
                    mark("t2")
                    _, _, losses = model.loss(outputs, dict(targets))
                    total = sum(v for layer in losses.values() for task in layer.values() for v in task.values())
                    mark("t3")
                    phase_end("loss")
                mark("t4")
                (total * self.loss_scale).backward()
                mark("t5")
                phase_end("backward")
        finally:
            for h in handles:
                h.remove()
            if capture:
                del model.matcher.forward

        if timing is not None:
            ms = lambda a, b: ev[a].elapsed_time(ev[b])
            row = {"forward_ms": ms("t0", "t1"), "decoder_fwd_ms": ms("dec0", "dec1"), "loss_ms": ms("t2", "t3"), "backward_ms": ms("t4", "t5")}
            row["step_ms"] = row["forward_ms"] + row["loss_ms"] + row["backward_ms"]
            for name, p in peaks.items():
                row[f"{name}_peak_gib"] = p / GiB
            row["step_peak_gib"] = max(peaks.values()) / GiB
            row["step_above_base_gib"] = (max(peaks.values()) - base) / GiB
            timing.append(row)
            return None
        if not capture:
            return None
        terms = {f"{ln}/{tn}/{n}": float(v.detach().float().sum()) for ln, layer in losses.items() for tn, task in layer.items() for n, v in task.items()}
        grads = {n: p.grad.detach().float().to("cpu", copy=True) / self.loss_scale for n, p in pl_module.named_parameters() if p.grad is not None}
        return {"total": float(total.detach().float().sum()), "terms": terms, "outputs": captured, "grads": grads, "match": match}

    def _time(self, pl_module, batch, run):
        self._set_backend(pl_module, run)
        pl_module.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        self._step(pl_module, batch, timing=[])  # warm-up
        rows = []
        for _ in range(self.iters):
            self._step(pl_module, batch, timing=rows)
        if not rows:
            return {}
        return {k: (max(r[k] for r in rows) if k.endswith("_gib") else sum(r[k] for r in rows) / len(rows)) for k in rows[0]}

    # ---- comparison -------------------------------------------------------------------------
    def _check(self, kind, diff, floor):
        limit = max(self.tol[kind], self.margin * floor if math.isfinite(floor) else 0.0)
        return {"diff": diff, "floor": floor, "limit": limit, "ok": bool(math.isfinite(diff) and diff <= limit)}

    def _compare(self, runs):
        ref, cus = runs["efficient"], runs["custom"]
        rerun, fp32 = runs["efficient_rerun"], runs.get("efficient_fp32")
        rel = lambda a, b: abs(a - b) / max(abs(b), 1e-12)
        checks = {}

        def add(name, kind, fn):
            c = self._check(kind, fn(cus, ref), fn(fp32, ref) if fp32 else 0.0)
            c["rerun"] = fn(rerun, ref)
            c["vs_fp32"] = fn(cus, fp32) if fp32 else None
            c["kind"] = kind
            checks[name] = c

        add("loss total", "loss", lambda a, b: rel(a["total"], b["total"]))
        assert ref["terms"].keys() == cus["terms"].keys(), "loss terms differ between backends"
        for term in ref["terms"]:
            # relative to the total loss: a near-zero term would otherwise dominate with a meaningless ratio
            add(f"loss {term}", "loss", lambda a, b, t=term: abs(a["terms"][t] - b["terms"][t]) / max(abs(ref["total"]), 1e-12))
        shared = sorted(ref["outputs"].keys() & cus["outputs"].keys())
        missing = sorted(ref["outputs"].keys() ^ cus["outputs"].keys())
        for key in shared:
            kind = "out" if ref["outputs"][key].is_floating_point() else "mask"
            add(f"output {key}", kind, lambda a, b, k=key: tensor_diff(a["outputs"][k], b["outputs"][k]))
        assert ref["grads"].keys() == cus["grads"].keys(), "parameters with gradients differ between backends"
        gd = {n: grad_diffs(r["grads"], ref["grads"]) for n, r in runs.items() if r and n != "efficient"}
        gd_c32 = grad_diffs(cus["grads"], fp32["grads"]) if fp32 else None
        for part in gd["custom"]:
            c = self._check("grad", gd["custom"][part]["rel"], gd["efficient_fp32"][part]["rel"] if fp32 else 0.0)
            c.update(kind="grad", rerun=gd["efficient_rerun"][part]["rel"], vs_fp32=gd_c32[part]["rel"] if fp32 else None,
                     cos=gd["custom"][part]["cos"])
            checks[f"grad {part}"] = c
        finite = {n: bool(math.isfinite(r["total"]) and all(torch.isfinite(g).all() for g in r["grads"].values())) for n, r in runs.items() if r}
        return {"checks": checks, "finite": finite, "missing_outputs": missing, "loss": {n: r["total"] for n, r in runs.items() if r},
                "passed": bool(not missing and finite["custom"] and finite["efficient"] and all(c["ok"] for c in checks.values()))}

    def _distances(self, a, ref):
        """quantity -> (kind, difference of run a from run ref)."""
        scale = max(abs(ref["total"]), 1e-12)
        d = {"loss total": ("loss", abs(a["total"] - ref["total"]) / scale)}
        for t in ref["terms"]:
            d[f"loss {t}"] = ("loss", abs(a["terms"][t] - ref["terms"][t]) / scale)
        for k in sorted(ref["outputs"].keys() & a["outputs"].keys()):
            kind = "out" if ref["outputs"][k].is_floating_point() else "mask"
            d[f"output {k}"] = (kind, tensor_diff(a["outputs"][k], ref["outputs"][k]))
        for part, g in grad_diffs(a["grads"], ref["grads"]).items():
            d[f"grad {part}"] = ("grad", g["rel"])
        return d

    @staticmethod
    def _moved(a, ref):
        """Per matcher row (layer x batch): number of targets assigned to another query than in `ref`."""
        return [int((x[:n] != y[:n]).sum()) for x, y, n in zip(a["match"]["idx"], ref["match"]["idx"], ref["match"]["n"].tolist())]

    def _pinned(self, pl_module, batch, ref, have_fp32):
        """custom (and efficient_fp32, the yardstick) vs efficient with efficient's assignment forced on them."""
        dist = {}
        for run in ("custom", "efficient_fp32") if have_fp32 else ("custom",):
            self._set_backend(pl_module, run)
            torch.cuda.empty_cache()
            dist[run] = self._distances(self._step(pl_module, batch, capture=True, pin=ref["match"]["idx"]), ref)
        checks = {}
        for name, (kind, diff) in dist["custom"].items():
            checks[name] = {"kind": kind, **self._check(kind, diff, dist["efficient_fp32"][name][1] if have_fp32 else 0.0)}
        return checks

    def _control(self, pl_module, batch, runs, rec):
        """custom vs efficient with decoder and task heads in fp32, judged against rerun noise and injected noise."""
        rerun = self._distances(runs["efficient_rerun"], runs["efficient"])

        def run_one(name):
            self._set_backend(pl_module, name)
            torch.cuda.empty_cache()
            r = self._step(pl_module, batch, capture=True)
            rec["loss"][name], rec["loss_terms"][name] = r["total"], r["terms"]
            return r

        ref = run_one("efficient_dec32")
        custom = self._distances(run_one("custom_dec32"), ref)
        noise = [self._distances(run_one(f"noise{i}_dec32"), ref) for i in range(NOISE_SEEDS)]
        bug = self._distances(run_one("bug_dec32"), ref)
        checks, caught = {}, []
        for name, (kind, diff) in custom.items():
            n = max((x[name][1] for x in noise), default=0.0)
            fixed = max(CONTROL_TOL[kind], self.margin * rerun[name][1])
            limit = max(fixed, NOISE_MARGIN * n if math.isfinite(n) else 0.0)
            checks[name] = {"kind": kind, "diff": diff, "noise": n, "bug": bug[name][1], "limit": limit,
                            "ok": bool(math.isfinite(diff) and diff <= limit), "fixed_ok": bool(math.isfinite(diff) and diff <= fixed)}
            if not bug[name][1] <= limit:
                caught.append(name)
        within = all(c["ok"] for c in checks.values())
        verdict = "FAIL" if not within else "PASS" if caught else "INCONCLUSIVE"
        return {"checks": checks, "passed": verdict == "PASS", "verdict": verdict, "bug_caught": len(caught),
                "noise": NOISE, "bug": BUG}

    def _print(self, idx, rec):
        print(f"\n[Equiv] batch {idx}: total loss  " + "  ".join(f"{n} {v:.6f}" for n, v in rec["loss"].items()), flush=True)
        print(f"  {'quantity':<52}{'custom-eff':>12}{'fp32-eff':>12}{'limit':>10}{'rerun':>10}{'custom-fp32':>13}")
        checks = rec["checks"]
        show = [k for k in checks if k == "loss total" or k.startswith("grad ") or k.startswith("output final/")]
        for kind in ("loss", "out", "mask"):  # plus the worst one of every kind
            ks = [k for k, c in checks.items() if c["kind"] == kind]
            if ks:
                show.append(max(ks, key=lambda k: checks[k]["diff"] / checks[k]["limit"]))
        show += [k for k, c in checks.items() if not c["ok"]]
        for k in dict.fromkeys(show):
            c = checks[k]
            v32 = "-" if c["vs_fp32"] is None else f"{c['vs_fp32']:.2e}"
            print(f"  {k[:51]:<52}{c['diff']:>12.2e}{c['floor']:>12.2e}{c['limit']:>10.1e}{c['rerun']:>10.1e}{v32:>13}" + ("" if c["ok"] else "   FAIL"))
        b16 = rec.get("bf16in")
        if b16:
            worst = max(b16, key=lambda k: b16[k]["diff"] / b16[k]["limit"])
            print(f"  custom with bf16 inputs vs efficient: {sum(c['ok'] for c in b16.values())}/{len(b16)} within the same limits; "
                  f"worst {worst}: {b16[worst]['diff']:.2e} (limit {b16[worst]['limit']:.1e})")
        if "matching" in rec:
            print("  targets matched to another query than in efficient (per layer): "
                  + "  ".join(f"{n} {v}" for n, v in rec["matching"].items()))
        pin = rec.get("pinned")
        if pin:
            print(f"  matching pinned to efficient's, custom vs efficient: {sum(c['ok'] for c in pin.values())}/{len(pin)} within limits")
            for k, c in pin.items():
                if k == "loss total" or k.startswith("grad ") or not c["ok"]:
                    print(f"    {k[:43]:<44}{c['diff']:>11.2e}{c['floor']:>12.2e}{c['limit']:>10.1e}" + ("" if c["ok"] else "   FAIL"))
        ctl = rec.get("control")
        if ctl is None:
            print("  fp32-decoder control: not available")
        else:
            cks = ctl["checks"]
            print(f"  fp32-decoder control (custom vs efficient): {sum(c['ok'] for c in cks.values())}/{len(cks)} within limits "
                  f"({sum(c['fixed_ok'] for c in cks.values())} within the fixed limits alone); deliberate {ctl['bug']:g} error flagged on "
                  f"{ctl['bug_caught']} quantities => {ctl['verdict']}")
            print(f"    {'worst per kind and every grad':<44}{'custom':>11}{'noise ' + format(ctl['noise'], 'g'):>13}{'bug':>11}{'limit':>10}")
            show = [k for k in cks if k.startswith("grad ")]
            for kind in ("loss", "out", "mask"):
                ks = [k for k, c in cks.items() if c["kind"] == kind]
                if ks:
                    show.append(max(ks, key=lambda k: cks[k]["diff"] / cks[k]["limit"]))
            show += [k for k, c in cks.items() if not c["ok"]]
            for k in dict.fromkeys(show):
                c = cks[k]
                print(f"    {k[:43]:<44}{c['diff']:>11.2e}{c['noise']:>13.2e}{c['bug']:>11.2e}{c['limit']:>10.1e}" + ("" if c["ok"] else "   FAIL"))
        n_ok = sum(c["ok"] for c in checks.values())
        print(f"  {n_ok}/{len(checks)} quantities within limits; finite: {rec['finite']}"
              + (f"; outputs present in only one backend: {rec['missing_outputs']}" if rec["missing_outputs"] else "")
              + f"  =>  {'PASS' if rec['passed'] else 'FAIL'}", flush=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx >= self.batches:
            return
        try:
            runs = {}
            for run in ("efficient", "efficient_rerun", "efficient_fp32", "custom", "custom_bf16in"):
                self._set_backend(pl_module, run)
                torch.cuda.empty_cache()
                try:
                    runs[run] = self._step(pl_module, batch, capture=True)
                except torch.cuda.OutOfMemoryError:
                    if run != "efficient_fp32":
                        raise
                    print("[Equiv] efficient_fp32 ran out of memory: only the absolute tolerances apply on this batch", flush=True)
                    runs[run] = None
            rec = self._compare(runs)
            rec["loss_terms"] = {n: r["terms"] for n, r in runs.items() if r}
            dist = self._distances(runs["custom_bf16in"], runs["efficient"])
            rec["bf16in"] = {n: {"diff": dist[n][1], "limit": c["limit"], "ok": bool(dist[n][1] <= c["limit"])} for n, c in rec["checks"].items()}
            rec["matching"] = {n: self._moved(r, runs["efficient"]) for n, r in runs.items() if r and n != "efficient"}
            try:
                rec["pinned"] = self._pinned(pl_module, batch, runs["efficient"], runs["efficient_fp32"] is not None)
            except Exception as exc:  # the extra check must not lose the main result
                rec["pinned_error"] = f"{type(exc).__name__}: {exc}"[:500]
                print(f"[Equiv] pinned-matching check failed: {rec['pinned_error']}", flush=True)
            runs.pop("custom_bf16in")
            runs.pop("efficient_fp32")  # free host memory before the control
            runs.pop("custom")
            rec["control"] = None
            try:
                rec["control"] = self._control(pl_module, batch, runs, rec)
            except Exception as exc:  # the control must not lose the main result
                rec["control_error"] = f"{type(exc).__name__}: {exc}"[:500]
                print(f"[Equiv] fp32-decoder control failed: {rec['control_error']}", flush=True)
            del runs
            rec["batch"] = batch_idx
            rec["perf"] = {}  # stays empty with EQUIV_ITERS=0 (correctness only)
            if USE_FLEX:
                try:
                    self._set_backend(pl_module, "flex")
                    torch.cuda.empty_cache()
                    flex = self._step(pl_module, batch, capture=True)
                    rec["loss"]["flex"], rec["loss_terms"]["flex"] = flex["total"], flex["terms"]
                    del flex
                    if self.iters:
                        rec["perf"]["flex"] = self._time(pl_module, batch, "flex")
                except Exception as exc:  # flex must not lose the custom vs efficient result
                    traceback.print_exc()
                    rec["flex_error"] = f"{type(exc).__name__}: {exc}"[:500]
                    print(f"[Equiv] flex failed: {rec['flex_error']}", flush=True)
            if self.iters:
                for run in TIMED:
                    rec["perf"][run] = self._time(pl_module, batch, run)
                rec["perf"]["custom_bf16"] = self._time(pl_module, batch, "custom_bf16in")
            self._print(batch_idx, rec)
            self.result["batches"].append(rec)
            self._write()
        except Exception:
            self.result["error"] = traceback.format_exc()
            self._write()
            trainer.should_stop = True
            raise
        finally:
            pl_module.zero_grad(set_to_none=True)
            self._set_backend(pl_module, "efficient")  # the next real training step runs on SDPA
        if batch_idx == self.batches - 1:
            self.result["complete"] = True
            self._write()
            trainer.should_stop = True

    def _write(self):
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self.result, f, indent=1)
