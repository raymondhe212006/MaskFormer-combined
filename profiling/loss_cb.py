"""Logs the training loss and wall time of every step to /prof/loss_<tag>.jsonl (one JSON line per step).

Used by run_loss_cmp.ps1 to compare the flex block-skip decoder against the torch (dense mask) decoder over the same
number of steps. Env:
  LOSSLOG_TAG      name of the run, used in the output file name (default "run")
  LOSSLOG_BACKEND  "flex" (the config as is, default), "torch" (switch every decoder attention to the dense-mask torch
                   backend = SDPA efficient, before training) or "custom" (the custom CUDA kernel; needs LOSSLOG_EXT, the
                   prebuilt .so). The skip decoder takes its dense path for torch and custom.
  LOSSLOG_EXT      path of the prebuilt custom attention extension (custom backend only)
  LOSSLOG_CKPT     optional Lightning checkpoint to start from (e.g. /prof/ckpt/after_epoch4.ckpt)
Same seed => same initial weights and data order in both runs, so the curves are directly comparable.
"""

import json
import os
import time
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback

from hepattn.models.attention import Attention


class LossLog(Callback):
    def __init__(self, out_dir: str = "/prof"):
        self.tag = os.environ.get("LOSSLOG_TAG", "run")
        self.backend = os.environ.get("LOSSLOG_BACKEND", "flex")
        self.ckpt = os.environ.get("LOSSLOG_CKPT", "")
        self.path = Path(out_dir) / f"loss_{self.tag}.jsonl"
        self.t0 = 0.0

    def on_train_start(self, trainer, pl_module):
        # validation is off in these runs: drop the callbacks that need val/loss at the end of the epoch
        from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

        trainer.callbacks = [cb for cb in trainer.callbacks if not isinstance(cb, (EarlyStopping, ModelCheckpoint))]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

        if self.ckpt:
            state = torch.load(self.ckpt, map_location="cpu", weights_only=False)["state_dict"]
            res = pl_module.load_state_dict(state, strict=False)
            print(f"[LossLog:{self.tag}] loaded {self.ckpt}: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}", flush=True)

        if self.backend in ("flex", "torch", "custom"):  # always set explicitly: the config may name any of them
            if self.backend == "custom":
                # prebuilt extension (the project image has no nvcc), see run_loss_cmp.ps1
                import importlib.util

                import hepattn.models.custom_attention as ca

                path = os.environ["LOSSLOG_EXT"]
                spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
                ca._ext_module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(ca._ext_module)
                print(f"[LossLog:{self.tag}] custom kernel extension: {path}", flush=True)
            dec = pl_module.model.decoder
            for m in dec.modules():
                if isinstance(m, Attention):
                    m.set_backend(self.backend, torch_compile=self.backend == "flex")  # flex is compiled, as in the configs
            dec.attn_type = self.backend
            for layer in dec.decoder_layers:
                layer.attn_type = self.backend
        print(f"[LossLog:{self.tag}] decoder backend: {self.backend}", flush=True)
        torch.cuda.reset_peak_memory_stats()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        torch.cuda.synchronize()
        self.t0 = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - self.t0)
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        rec = {
            "step": batch_idx,
            "loss": float(loss.detach().float().item()),
            "ms": ms,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[LossLog:{self.tag}] step {batch_idx:4d} loss {rec['loss']:.5f} {ms:8.1f} ms peak {rec['peak_gib']:.2f} GiB", flush=True)
