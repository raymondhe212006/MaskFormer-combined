"""FORWARD+BACKWARD time and peak-memory benchmark on REAL decoder inputs:
original custom kernel vs new custom kernel vs SDPA-efficient vs flex.

Thin extension of attncmp_cb.AttnCompare (same capture of every decoder cross-attention's q/k/v, masks and upstream
gradient, same float64 correctness check, same per-call and per-layer time / MiB tables); it only adds two custom
backends so both kernel builds can be compared in one run:
  custom_org   original custom kernel  (ATTNCMP_EXT,  built from custom_attention_kernels_org.cu)
  custom_new   new custom kernel       (ATTNCMP_EXT2, built from custom_attention_host.cu + .cuh)
plus the existing efficient / flex / flex+bm / math backends. Both custom backends get what attn_type 'custom' passes
(raw mask + separate q/kv padding masks).

Env: ATTNCMP_EXT, ATTNCMP_EXT2, ATTNCMP_BACKENDS, ATTNCMP_BATCH, ATTNCMP_LAYERS, ATTNCMP_CKPT, ATTNCMP_ITERS, ATTNCMP_TOL.
Time = mean fwd+bwd ms over ATTNCMP_ITERS; MiB = peak allocated during fwd+bwd above the inputs.
"""
import importlib.util
import os

import attncmp_cb
from attncmp_cb import AttnCompare

BACKENDS = ("custom_org", "custom_new", "efficient", "flex", "flex+bm", "math")


def _load(path):
    name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class AttnBwdCompare(AttnCompare):
    def __init__(self):
        attncmp_cb.ALL_BACKENDS = BACKENDS  # let the parent accept the new backend names
        os.environ.setdefault("ATTNCMP_BACKENDS", "custom_org,custom_new,efficient,flex")
        os.environ.setdefault("ATTNCMP_ITERS", "10")
        super().__init__()
        self.exts = {}
        orig_make_fns = attncmp_cb.make_fns

        def make_fns(rec, ca):
            fns = orig_make_fns(rec, ca)
            raw, qm, km, scale = rec["raw"], rec["q_mask"], rec["kv_mask"], rec["scale"]

            def custom(which):
                def f(q, k, v):
                    ca._ext_module = self.exts[which]  # custom_attention() (fwd and bwd) uses whichever build is installed
                    return ca.custom_attention(q, k, v, mask=raw, q_mask=qm, kv_mask=km, scale=scale)

                return f

            for which in self.exts:
                fns[which] = custom(which)
            return fns

        attncmp_cb.make_fns = make_fns

    def _load_ext(self):
        import hepattn.models.custom_attention as ca

        self.ca = ca
        for backend, var in (("custom_org", "ATTNCMP_EXT"), ("custom_new", "ATTNCMP_EXT2")):
            if backend in self.backends:
                self.exts[backend] = _load(os.environ[var])
                print(f"[AttnBwd] {backend}: {os.environ[var]}", flush=True)
