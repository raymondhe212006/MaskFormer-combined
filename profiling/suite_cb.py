"""Full comparison suite: custom kernel vs SDPA memory-efficient vs flex in several precisions (used by run_suite.ps1).

Precision modes. In the full step they apply to the decoder and task heads only: the encoder stays on bf16 autocast in
every run, because its flash-varlen attention has no fp32 path.
  fp32    decoder and task heads without autocast, attention q/k/v fp32
  fp16    decoder and task heads under fp16 autocast, attention q/k/v cast to fp16 for every backend (loss scaled)
  bf16    bf16 autocast, attention q/k/v cast to bf16 for every backend
  mixed   bf16 autocast, attention inputs left as the model produces them: what a bf16-mixed training run does
          (SDPA is autocast to bf16; flex and custom get the fp32 q/k/v)

SuiteStep   (full step) for every mode x backend: forward + loss + backward on the same weights and batch.
            Correctness: distance of loss terms, outputs, attention masks and gradients from the fp32 SDPA-efficient
            run, with that run's Hungarian matching forced on every run (see equiv_cb.py). Time and peak memory.
SuiteKernel (attention only) every captured decoder attention call, per mode x backend: error against an exact float64
            reference on the same rounded q/k/v/dout, time and peak memory of forward + backward.

The verdicts are computed by suite_summary.py. Env: the EQUIV_* / ATTNCMP_* variables of equiv_cb.py and attncmp_cb.py,
plus SUITE_MODES (default fp32,fp16,bf16,mixed) and SUITE_JSON (SuiteKernel output).
"""
import json
import os
import traceback

import torch
import torch._dynamo

import attncmp_cb as ac
from equiv_cb import Equivalence
from hepattn.models.attention import Attention

MODES = tuple(m for m in os.environ.get("SUITE_MODES", "fp32,fp16,bf16,mixed").split(",") if m)
_WANTED = os.environ.get("SUITE_BACKENDS", "efficient,custom,flex").split(",")
BACKENDS = tuple(b for b in ("efficient", "custom", "flex") if b in _WANTED)
CAST = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16, "mixed": None}
FP16_SCALES = (1024.0, 32.0, 1.0)


def _short(exc):
    return f"{type(exc).__name__}: {exc}".splitlines()[0][:300]


# ---------------------------------------------------------------- full step
class SuiteStep(Equivalence):
    def on_train_start(self, trainer, pl_module):
        super().on_train_start(trainer, pl_module)
        for name in ("recompile_limit", "cache_size_limit"):  # flex is compiled per call shape AND dtype
            if hasattr(torch._dynamo.config, name):
                setattr(torch._dynamo.config, name, 256)
        self.scales = {}
        self.result.update(modes=list(MODES), backends=list(BACKENDS))

    def _set_backend(self, pl_module, run):
        """run: "<mode>:<backend>", or a plain backend name = normal training precision."""
        mode, _, backend = run.rpartition(":")
        mode = mode or "mixed"
        super()._set_backend(pl_module, backend)
        if mode in ("fp32", "fp16"):  # bf16 and mixed: the decoder runs under the step's bf16 autocast
            for m in (pl_module.model.decoder, *pl_module.model.tasks):
                m.forward = self._in_precision(m.forward, mode)
        self.loss_scale = getattr(self, "scales", {}).get(run, FP16_SCALES[0]) if mode == "fp16" else 1.0
        if CAST[mode] is not None:
            for m in pl_module.model.decoder.modules():
                if isinstance(m, Attention):
                    m.attn = self._cast(m.attn, CAST[mode])

    @staticmethod
    def _in_precision(fn, mode):
        def forward(x, *args, **kwargs):
            for key, value in list(x.items()):  # in place: callers rely on the same dict
                if isinstance(value, torch.Tensor) and value.is_floating_point():
                    x[key] = value.float()
            with torch.autocast("cuda", dtype=torch.float16, enabled=mode == "fp16"):
                return fn(x, *args, **kwargs)

        return forward

    @staticmethod
    def _cast(fn, dtype):
        def attn(q, k, v, **kwargs):
            return fn(q.to(dtype), k.to(dtype), v.to(dtype), **kwargs)

        return attn

    def _captured(self, pl_module, batch, run, pin):
        """One captured step. In fp16 the loss scale is lowered until the gradients are finite."""
        scales = FP16_SCALES if run.startswith("fp16:") else (1.0,)
        for scale in scales:
            self.scales[run] = scale
            self._set_backend(pl_module, run)
            torch.cuda.empty_cache()
            r = self._step(pl_module, batch, capture=True, pin=pin)
            finite = bool(torch.isfinite(torch.tensor(r["total"])) and all(torch.isfinite(g).all() for g in r["grads"].values()))
            if finite:
                break
        # padding sentinels are finfo(dtype).min, which differs between precisions: make them all the same value
        for key, t in r["outputs"].items():
            if t.is_floating_point():
                r["outputs"][key] = torch.where(t.abs() >= 65000, t.sign() * 1e38, t)
        r["finite"], r["scale"] = finite, self.scales[run]
        return r

    def _correctness(self, pl_module, batch, rec):
        ref, ref_name = None, None
        for name in ("fp32:efficient", "bf16:efficient"):
            try:
                ref, ref_name = self._captured(pl_module, batch, name, None), name
                break
            except torch.cuda.OutOfMemoryError as exc:
                print(f"[Equiv] reference {name} ran out of memory: {_short(exc)}", flush=True)
        if ref is None:
            raise RuntimeError("no reference run fits in GPU memory")
        rec["reference"] = ref_name
        pin = ref["match"]["idx"]
        for mode in MODES:
            for backend in BACKENDS:
                run = f"{mode}:{backend}"
                try:
                    r = self._captured(pl_module, batch, run, pin)
                    dist = {q: {"kind": kind, "diff": diff} for q, (kind, diff) in self._distances(r, ref).items()}
                    rec["runs"][run] = {"loss": r["total"], "finite": r["finite"], "loss_scale": r["scale"],
                                        "moved": sum(self._moved(r, ref)), "dist": dist,
                                        "missing_outputs": len(ref["outputs"].keys() - r["outputs"].keys())}
                    worst = {k: max((d["diff"] for d in dist.values() if d["kind"] == k), default=0.0) for k in ("loss", "out", "mask", "grad")}
                    print(f"[Equiv] {run:<16} loss {r['total']:.6f}  worst diff vs {ref_name}: "
                          + "  ".join(f"{k} {v:.1e}" for k, v in worst.items()) + f"  targets moved {rec['runs'][run]['moved']}", flush=True)
                    del r
                except Exception as exc:  # one failing combination must not lose the others
                    traceback.print_exc()
                    rec["runs"][run] = {"error": _short(exc)}
                    print(f"[Equiv] {run} Error: {_short(exc)}", flush=True)
                    torch.cuda.empty_cache()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx >= self.batches:
            return
        rec = {"batch": batch_idx, "runs": {}, "perf": {}}
        try:
            self._correctness(pl_module, batch, rec)
            if self.iters:
                for mode in MODES:
                    for backend in BACKENDS:
                        run = f"{mode}:{backend}"
                        try:
                            rec["perf"][run] = self._time(pl_module, batch, run)
                            p = rec["perf"][run]
                            print(f"[Equiv] {run:<16} step {p['step_ms']:.0f} ms  peak {p['step_peak_gib']:.2f} GiB", flush=True)
                        except Exception as exc:
                            rec["perf"][run] = {"error": _short(exc)}
                            print(f"[Equiv] {run} timing Error: {_short(exc)}", flush=True)
                            torch.cuda.empty_cache()
            self.result["batches"].append(rec)
        except Exception:
            self.result["error"] = traceback.format_exc()
            trainer.should_stop = True
            raise
        finally:
            self._write()
            pl_module.zero_grad(set_to_none=True)
            self._set_backend(pl_module, "efficient")  # the next real training step runs as configured
        if batch_idx == self.batches - 1:
            self.result["complete"] = True
            self._write()
            trainer.should_stop = True


# ---------------------------------------------------------------- attention kernel only
class SuiteKernel(ac.AttnCompare):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.armed:
            return
        self.armed = False
        trainer.should_stop = True
        torch.cuda.empty_cache()
        result = {"device": torch.cuda.get_device_name(), "modes": list(MODES), "calls": {}, "complete": False}
        for key in sorted(self.records, key=lambda s: (int(s.split()[1]), s)):
            rec = self.records.pop(key)
            if "g" not in rec:
                rec["g"] = torch.randn_like(rec["q"])
            # the result is linear in dout: scale it to max 1 so that it does not underflow when rounded to fp16
            g = rec["g"].float()
            rec["g"] = g / g.abs().max().clamp(min=1e-30)
            B, H, Q, D = rec["q"].shape
            result["calls"][key] = {"shape": [B, H, Q, rec["k"].shape[2], D], "modes": {}}
            for mode in MODES:
                try:
                    result["calls"][key]["modes"][mode] = self._mode(key, rec, mode)
                except Exception as exc:
                    traceback.print_exc()
                    result["calls"][key]["modes"][mode] = {"error": _short(exc)}
                torch.cuda.empty_cache()
                self._dump(result)
            del rec
        result["complete"] = True
        self._dump(result)

    @staticmethod
    def _dump(result):
        with open(os.environ["SUITE_JSON"], "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)

    def _mode(self, key, rec, mode):
        dtype = CAST[mode]
        r = dict(rec) if dtype is None else dict(rec, **{n: rec[n].to(dtype) for n in ("q", "k", "v", "g")})
        # leaves() clones, so .to() on a strided view must keep a (B, H, S, Dh) layout: it does, strides may be compacted
        vis = r["merged"][:, 0] if r["merged"] is not None else None
        live = vis.any(-1) if vis is not None else torch.ones(r["q"].shape[0], r["q"].shape[2], dtype=torch.bool, device=r["q"].device)
        want = ac.reference(r["q"], r["k"], r["v"], vis, r["g"], r["scale"])
        fns = ac.make_fns(r, self.ca)
        out = {}
        backends = list(BACKENDS) + (["flex+bm"] if "flex" in BACKENDS and r["raw"] is not None else [])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode == "mixed"):
            for b in backends:
                row = {}
                try:
                    with torch.enable_grad():
                        o, dq, dk, dv = ac.run_once(fns[b], r)
                    errs = [ac.rel_err(o, want[0], live), ac.rel_err(dq, want[1], live), ac.rel_err(dk, want[2]), ac.rel_err(dv, want[3])]
                    row["errs"] = errs
                    row["nonfinite"] = sum(int((~torch.isfinite(t)).sum()) for t in (o, dq, dk, dv))
                    del o, dq, dk, dv
                    if self.iters:
                        with torch.enable_grad():
                            row["ms"], row["mib"] = ac.timeit(fns[b], r, self.iters)
                except Exception as exc:
                    row["error"] = _short(exc)
                    torch.cuda.empty_cache()
                out[b] = row
                text = row["error"] if "error" in row else "max rel err %.1e" % max(row["errs"])
                if "ms" in row:
                    text += f"  {row['ms']:.2f} ms  {row['mib']:.0f} MiB"
                print(f"[AttnCompare] {key:<14} {mode:<6} {b:<10} {text}", flush=True)
            if self.iters and "flex" in BACKENDS and r["raw"] is not None:
                try:
                    ms, mib = ac.measure(lambda: ac.build_bm(r), self.iters)
                    out["bm build"] = {"ms": ms, "mib": mib}
                except Exception as exc:
                    out["bm build"] = {"error": _short(exc)}
        return out
