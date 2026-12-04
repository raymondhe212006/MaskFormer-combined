"""Per-call stats of every decoder attention in a real training step (used by run_step_cmp.ps1).

Two levels, for q_ca, kv_ca, q_sa of every decoder layer (GPU synced around each measurement):

  module  the whole Attention module: qkv projections + attention + out_proj (forward only)
  kernel  ONLY the attention call itself, `Attention.attn` = custom kernel | SDPA efficient | flex_attention,
          forward AND backward. Mask building / padding / dense-mask conversion done before the call are NOT included.

kernel columns:
  f_ms / f_kept / f_peak   forward time; memory kept after the call (output + whatever autograd saves, minus before);
                           peak inside the call above the memory before it
  b_ms / b_peak            backward time of the kernel (from the output grad arriving until dq, dk, dv are all produced);
                           peak inside the backward above the memory when it started (includes the incoming grad)

  prep    work a backend does BEFORE its kernel call, timed and memory-measured separately (forward only, the backward of the
          mask ops is not tracked since masks need no grad):
            flex   build_sparse_ca  (skip_decoder; builds the BlockMask and its transpose once per layer, shared by q_ca and kv_ca)
            torch  merge_masks      (attention.py; padding + attn masks merged into the dense mask SDPA gets, every call)
          custom reads the bool mask directly, so it has no prep.
          Extra lines in the file: "step  prep:<fn>  ms  kept_MiB  peak_MiB" (MiB above the memory before the call).

Eager (the compiled decoder is undone so the hooks run). ATTNSTAT_STEPS steps after 1 warm-up, then stops.
Writes <out_dir>/attn_stats_eager.txt, one line per call:
  step  name  mod_ms  mod_kept  mod_peak  f_ms  f_kept  f_peak  b_ms  b_peak     (memory in MiB)
"""
import os
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback

from hepattn.models.attention import Attention

MiB = 2**20


def ev_pair():
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


class AttnStats(Callback):
    def __init__(self, out_dir: str = "/prof"):
        self.steps = int(os.environ.get("ATTNSTAT_STEPS", "3"))
        self.out_file = Path(out_dir) / "attn_stats_eager.txt"
        self.rows = []
        self.cur = {}
        self.carry = {}  # peak reached in the module before the kernel call reset the counter
        self.rec = {}  # per call: partial row, completed when the kernel backward finishes
        self.step = -1
        self.handles = []
        self.active = None  # name of the Attention module currently in forward
        self.prep = []

    def on_train_start(self, trainer, pl_module):
        dec = pl_module.model.decoder
        if getattr(dec, "_compiled_call_impl", None) is not None:
            dec._compiled_call_impl = None
        self.out_file.write_text("")
        self._patch_prep()
        for name, m in dec.named_modules():
            if isinstance(m, Attention):
                short = name.replace("decoder_layers.", "L").replace(".fn", "").replace(".", " ")
                self.handles.append(m.register_forward_pre_hook(self._pre(short), with_kwargs=True))
                self.handles.append(m.register_forward_hook(self._post(short), with_kwargs=True))
                object.__setattr__(m, "attn", self._wrap(short, m.attn))  # shadows the backend function on this instance

    # ---- prep (mask building done before the kernel) ----------------------------------------
    def _patch_prep(self):
        import hepattn.models.attention as attention_mod

        mods = [(attention_mod, "merge_masks")]
        try:
            import hepattn.models.skip_decoder as skip_mod

            mods.append((skip_mod, "build_sparse_ca"))
        except ImportError:
            pass
        for mod, fname in mods:
            setattr(mod, fname, self._wrap_prep(fname, getattr(mod, fname)))

    def _wrap_prep(self, fname, fn):
        def wrapped(*args, **kwargs):
            torch.cuda.synchronize()
            a0 = torch.cuda.memory_allocated()
            before = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            e0, e1 = ev_pair()
            e0.record()
            out = fn(*args, **kwargs)
            e1.record()
            torch.cuda.synchronize()
            peak_abs = torch.cuda.max_memory_allocated()
            if self.active is not None:  # keep the enclosing module's peak right: the reset above hid `before`
                self.carry[self.active] = max(self.carry.get(self.active, 0), before, peak_abs)
            if self.step >= 1:
                kept = torch.cuda.memory_allocated() - a0
                self.prep.append((self.step, "prep:" + fname, e0.elapsed_time(e1), kept / MiB, (peak_abs - a0) / MiB))
            return out

        return wrapped

    # ---- module level (forward) -------------------------------------------------------------
    def _pre(self, name):
        def pre(module, args, kwargs):
            torch.cuda.synchronize()
            ev = ev_pair()
            self.cur[name] = (torch.cuda.memory_allocated(), ev)
            self.active = name
            self.carry[name] = 0
            torch.cuda.reset_peak_memory_stats()
            ev[0].record()

        return pre

    def _post(self, name):
        def post(module, args, kwargs, output):
            a0, ev = self.cur.pop(name)
            self.active = None
            ev[1].record()
            torch.cuda.synchronize()
            kept = torch.cuda.memory_allocated() - a0
            peak = max(self.carry.pop(name), torch.cuda.max_memory_allocated()) - a0
            r = self.rec.pop(name, None)
            if self.step >= 1 and r is not None:
                r.update(mod_ms=ev[0].elapsed_time(ev[1]), mod_kept=kept / MiB, mod_peak=peak / MiB)

        return post

    # ---- kernel level (forward + backward of Attention.attn) --------------------------------
    def _wrap(self, name, fn):
        def wrapped(q, k, v, *args, **kwargs):
            torch.cuda.synchronize()
            self.carry[name] = torch.cuda.max_memory_allocated()  # module peak so far
            a0 = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            e0, e1 = ev_pair()
            e0.record()
            out = fn(q, k, v, *args, **kwargs)
            e1.record()
            torch.cuda.synchronize()
            r = dict(step=self.step, name=name, f_ms=e0.elapsed_time(e1), f_kept=(torch.cuda.memory_allocated() - a0) / MiB,
                     f_peak=(torch.cuda.max_memory_allocated() - a0) / MiB, b_ms=float("nan"), b_peak=float("nan"))
            self.carry[name] = max(self.carry[name], torch.cuda.max_memory_allocated())
            self.rec[name] = r
            if self.step >= 1 and out.requires_grad:
                self._track_backward(r, out, (q, k, v))
            return out

        return wrapped

    def _track_backward(self, r, out, inputs):
        st = {"a0": 0, "ev": None, "left": 0}

        def start(grad):
            torch.cuda.synchronize()
            st["a0"] = torch.cuda.memory_allocated()
            st["ev"] = ev_pair()
            torch.cuda.reset_peak_memory_stats()
            st["ev"][0].record()

        def end(grad):
            st["left"] -= 1
            if st["left"] == 0:
                st["ev"][1].record()
                torch.cuda.synchronize()
                r["b_ms"] = st["ev"][0].elapsed_time(st["ev"][1])
                r["b_peak"] = (torch.cuda.max_memory_allocated() - st["a0"]) / MiB
                self.rows.append(r)

        out.register_hook(start)
        for t in inputs:
            if t.requires_grad:
                st["left"] += 1
                t.register_hook(end)

    # ---- step boundaries --------------------------------------------------------------------
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.step = batch_idx

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx >= self.steps:
            keys = ("mod_ms", "mod_kept", "mod_peak", "f_ms", "f_kept", "f_peak", "b_ms", "b_peak")
            with self.out_file.open("w") as f:
                for r in self.rows:
                    f.write(f"{r['step']}\t{r['name']}\t" + "\t".join(f"{r.get(k, float('nan')):.3f}" for k in keys) + "\n")
                for r in self.prep:
                    f.write("\t".join([str(r[0]), r[1], f"{r[2]:.3f}", f"{r[3]:.1f}", f"{r[4]:.1f}"]) + "\n")
            print(f"[AttnStats] wrote {len(self.rows)} rows to {self.out_file}", flush=True)
            trainer.should_stop = True
