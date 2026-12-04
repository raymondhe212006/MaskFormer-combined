"""Checks that a config with attn_type: custom really trains on the custom CUDA kernel (used by run_custom_train.ps1).

It does NOT switch any backend: whatever the YAML built is what runs. It only
  1. loads the prebuilt extension (the runtime image has no nvcc) and counts every call into its attn_fwd / attn_bwd,
  2. prints the attn_type of every decoder attention as built from the YAML,
  3. after the run, requires every training step to have made one forward and one backward kernel call per decoder
     attention. A silent fallback (unsupported head dim / dtype -> pure torch) or a wrong YAML shows up as FAIL.

Env: VERIFY_EXT = path of the prebuilt extension .so
"""
import importlib.util
import math
import os
from types import SimpleNamespace

from lightning.pytorch.callbacks import Callback

import hepattn.models.custom_attention as ca
from hepattn.models.attention import Attention


class VerifyCustom(Callback):
    def __init__(self):
        self.n = {"fwd": 0, "bwd": 0}
        self.steps = []  # (fwd calls, bwd calls, loss)
        self.expected = 0
        self.wrong = []

    def on_train_start(self, trainer, pl_module):
        from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

        trainer.callbacks = [cb for cb in trainer.callbacks if not isinstance(cb, (EarlyStopping, ModelCheckpoint))]
        path = os.environ["VERIFY_EXT"]
        spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)

        def counted(kind, fn):
            def call(*args):
                self.n[kind] += 1
                return fn(*args)

            return call

        ca._ext_module = SimpleNamespace(attn_fwd=counted("fwd", ext.attn_fwd), attn_bwd=counted("bwd", ext.attn_bwd))

        dec = pl_module.model.decoder
        print(f"[Verify] decoder class: {type(dec).__name__}", flush=True)
        for name, m in dec.named_modules():
            if isinstance(m, Attention):
                self.expected += 1
                print(f"[Verify]   {name:<32} attn_type = {m.attn_type}", flush=True)
                if m.attn_type != "custom":
                    self.wrong.append(name)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.n.update(fwd=0, bwd=0)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        loss = float(loss.detach().float())
        self.steps.append((self.n["fwd"], self.n["bwd"], loss))
        print(f"[Verify] step {batch_idx:4d}  loss {loss:10.4f}  kernel calls: fwd {self.n['fwd']}  bwd {self.n['bwd']}", flush=True)

    def on_train_end(self, trainer, pl_module):
        problems = []
        if not self.expected:
            problems.append("no Attention modules found in the decoder")
        if self.wrong:
            problems.append(f"{len(self.wrong)}/{self.expected} decoder attentions are not 'custom' in the YAML")
        bad = [i for i, (f, b, _) in enumerate(self.steps) if f != self.expected or b != self.expected]
        if not self.steps or bad:
            problems.append(f"expected {self.expected} fwd and {self.expected} bwd kernel calls per step; mismatch in {len(bad)}/{len(self.steps)} steps")
        if any(not math.isfinite(s[2]) for s in self.steps):
            problems.append("non-finite loss")
        if problems:
            print("[Verify] FAIL: " + "; ".join(problems), flush=True)
        else:
            print(f"[Verify] PASS: {len(self.steps)} steps, all {self.expected} decoder attentions built as 'custom' from the YAML, "
                  f"each ran forward and backward on the CUDA kernel every step; loss {self.steps[0][2]:.4f} -> {self.steps[-1][2]:.4f}", flush=True)
