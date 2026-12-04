"""FORWARD-ONLY benchmark on REAL decoder inputs: original custom kernel vs new custom kernel vs SDPA-efficient vs flex.

Reuses the capture machinery of attncmp_cb.AttnCompare (one training step with the real model / real events / bf16-mixed
captures q/k/v + masks of every decoder cross-attention, q_ca and kv_ca), but only replays the FORWARD pass, so it works
for a kernel that has no backward yet.

Backends (ATTNCMP_BACKENDS, comma separated):
  custom_org   original custom kernel      (ATTNCMP_EXT,  built from custom_attention_kernels_org.cu)
  custom_new   new custom kernel           (ATTNCMP_EXT2, built from custom_attention_host.cu + .cuh)
  efficient    SDPA EFFICIENT_ATTENTION only, merged mask (attn_type 'torch')
  flex         compiled flex_attention with the 128x128 BlockMask from build_sparse_ca, mask prebuilt (kernel only)
  flex+bm      same, but the BlockMask is built inside every call
Both custom backends get what attn_type 'custom' passes: raw mask + separate q/kv padding masks.

Correctness: forward output vs an exact float64 reference, on rows with >= 1 visible key (rows with none must be 0).
Time (ms) is the mean forward time over ATTNCMP_ITERS runs after a warm-up; MiB is peak allocation above the inputs.

Env: ATTNCMP_EXT, ATTNCMP_EXT2, ATTNCMP_BATCH, ATTNCMP_LAYERS, ATTNCMP_CKPT, ATTNCMP_ITERS (default 20), ATTNCMP_TOL.
"""
import importlib.util
import os
import sys
import traceback

import torch
from torch.nn.attention import SDPBackend

from attncmp_cb import AttnCompare, _flex_call, _sdpa, build_bm, measure, reference, rel_err

BACKENDS = ("custom_org", "custom_new", "efficient", "flex", "flex+bm")


def _load(path):
    name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class AttnFwdCompare(AttnCompare):
    def __init__(self):  # deliberately not calling super().__init__ (it validates the backward-harness backend names)
        self.batch = int(os.environ.get("ATTNCMP_BATCH", "0"))
        lay = os.environ.get("ATTNCMP_LAYERS", "all")
        self.layers = None if lay == "all" else {int(x) for x in lay.split(",")}
        self.backends = [b for b in os.environ.get("ATTNCMP_BACKENDS", ",".join(BACKENDS)).split(",") if b]
        bad = set(self.backends) - set(BACKENDS)
        assert not bad, f"unknown backends {bad}; choose from {BACKENDS}"
        self.iters = int(os.environ.get("ATTNCMP_ITERS", "20"))
        self.tol = float(os.environ.get("ATTNCMP_TOL", "2e-2"))
        self.armed = False
        self.records, self.pending = {}, {}
        self.ca = None
        self.exts = {}

    def _load_ext(self):
        import hepattn.models.custom_attention as ca

        self.ca = ca
        for backend, var in (("custom_org", "ATTNCMP_EXT"), ("custom_new", "ATTNCMP_EXT2")):
            if backend in self.backends:
                self.exts[backend] = _load(os.environ[var])
                print(f"[AttnFwd] {backend}: {os.environ[var]}", flush=True)

    # -- one forward function per backend
    def _fns(self, rec):
        raw, qm, km, merged, scale = rec["raw"], rec["q_mask"], rec["kv_mask"], rec["merged"], rec["scale"]
        ca = self.ca
        cache = {}

        def custom(which):
            def f(q, k, v):
                ca._ext_module = self.exts[which]  # custom_attention() calls whichever build is installed here
                return ca.custom_attention(q, k, v, mask=raw, q_mask=qm, kv_mask=km, scale=scale)

            return f

        def flex(q, k, v):
            if "bm" not in cache:
                cache["bm"] = build_bm(rec)
            return _flex_call(q, k, v, cache["bm"], scale)

        return {
            "custom_org": custom("custom_org") if "custom_org" in self.exts else None,
            "custom_new": custom("custom_new") if "custom_new" in self.exts else None,
            "efficient": lambda q, k, v: _sdpa(q, k, v, merged, scale, SDPBackend.EFFICIENT_ATTENTION),
            "flex": flex,
            "flex+bm": lambda q, k, v: _flex_call(q, k, v, build_bm(rec), scale),
        }

    @torch.no_grad()
    def compare(self, key, rec, summary):
        q, k, v = rec["q"], rec["k"], rec["v"]
        B, H, Q, D = q.shape
        K = k.shape[2]
        if "g" not in rec:
            rec["g"] = torch.randn_like(q)
        vis = rec["merged"][:, 0] if rec["merged"] is not None else None
        live = vis.any(-1) if vis is not None else torch.ones(B, Q, dtype=torch.bool, device=q.device)
        dens = vis.float().mean().item() if vis is not None else 1.0
        print(f"\n{key}: B={B} H={H} Q={Q} K={K} Dh={D} {str(q.dtype).split('.')[-1]}  q stride {tuple(q.stride())}  "
              f"density {dens:.3%}  rows with no visible key {(~live).float().mean().item():.1%}", flush=True)
        ref_out = reference(q, k, v, vis, rec["g"], rec["scale"])[0]
        print(f"  {'backend':<12}{'fwd rel err':>13}{'nonfinite':>11}{'|out| empty':>13}" + (f"{'ms':>10}{'MiB':>9}" if self.iters else ""))
        fns = self._fns(rec)
        for b in self.backends:
            line = f"  {b:<12}"
            s = summary[b]
            s["n"] += 1
            try:
                out = fns[b](q, k, v)
                err = rel_err(out, ref_out, live)
                nonfin = int((~torch.isfinite(out)).sum())
                empty = out[(~live)[:, None, :, None].expand_as(out)].float()
                e_txt = "-" if empty.numel() == 0 else (f"{empty.abs().max().item():.1e}" if torch.isfinite(empty).all() else "NaN")
                line += f"{err:>13.2e}{nonfin:>11d}{e_txt:>13}"
                ok = nonfin == 0 and err <= self.tol
                del out
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(line + "OOM", flush=True)
                continue
            except Exception as exc:
                traceback.print_exc()
                print(line + f"  ERROR {type(exc).__name__}: {str(exc).splitlines()[0][:120]}", flush=True)
                continue
            if self.iters:
                try:
                    t, mem = measure(lambda: fns[b](q, k, v), self.iters)
                    self.perf[key][b] = (t, mem)
                    line += f"{t:>10.3f}{mem:>9.0f}"
                except torch.cuda.OutOfMemoryError:
                    line += f"{'OOM':>10}{'OOM':>9}"
                torch.cuda.empty_cache()
            print(line + ("" if ok else "   FAIL"), flush=True)
            s["pass"] += ok
            prev = s["worst"]
            s["worst"] = err if prev is None or err != err else (prev if prev != prev else max(prev, err))
        if self.iters and rec["raw"] is not None and "flex+bm" in self.backends:
            try:
                t, mem = measure(lambda: build_bm(rec), self.iters)
                self.perf[key]["bm build"] = (t, mem)
                print(f"  {'bm build':<12}build_sparse_ca alone{t:>34.3f}{mem:>9.0f}", flush=True)
            except torch.cuda.OutOfMemoryError:
                pass
            torch.cuda.empty_cache()
        del ref_out

    def print_summary(self, summary):
        print("\n[AttnFwd] forward correctness over all captured calls")
        print(f"  {'backend':<12}{'passed':>10}{'worst rel err':>16}")
        for b, s in summary.items():
            w = "-" if s["worst"] is None else f"{s['worst']:.2e}"
            frac = f"{s['pass']}/{s['n']}"
            print(f"  {b:<12}{frac:>10}{w:>16}")
        if not self.iters:
            return
        print("\n[AttnFwd] forward time (ms) per call / peak memory (MiB above inputs)")
        print(f"  {'call':<16}" + "".join(f"{c + ' ms':>13}{'MiB':>8}" for c in self.backends))
        for key, row in self.perf.items():
            print(f"  {key:<16}" + "".join((f"{row[c][0]:>13.3f}{row[c][1]:>8.0f}" if c in row else f"{'-':>13}{'-':>8}") for c in self.backends))

        # totals over every captured call, only counting calls where ALL backends produced a time
        keys = [k for k, row in self.perf.items() if all(b in row for b in self.backends)]
        print(f"\n[AttnFwd] total over the {len(keys)} calls where every backend ran (sum of ms, max of MiB)")
        tot = {b: (sum(self.perf[k][b][0] for k in keys), max((self.perf[k][b][1] for k in keys), default=0)) for b in self.backends}
        base = tot.get("custom_org", (0, 0))[0]
        print(f"  {'backend':<12}{'ms':>10}{'MiB':>9}{'vs custom_org':>16}{'vs efficient':>15}")
        eff = tot.get("efficient", (0, 0))[0]
        for b in self.backends:
            ms, mib = tot[b]
            r1 = f"{base / ms:.2f}x" if base and ms else "-"
            r2 = f"{eff / ms:.2f}x" if eff and ms else "-"
            print(f"  {b:<12}{ms:>10.3f}{mib:>9.0f}{r1:>16}{r2:>15}")
        print("  (speed-up > 1 means faster than that reference)")
        sys.stdout.flush()
