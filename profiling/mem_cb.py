import os
import time
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback

GIB = 2**30


class MemCheckpoints(Callback):
    """Print GPU memory after each stage of a training step, to see where it peaks.

    At every checkpoint it records the allocated memory and the PEAK since the previous
    checkpoint (then resets the peak), so a transient spike inside a stage is attributed to
    that stage. Stages: encoder, each decoder layer's cross-attention (q_ca: queries <- nodes,
    kv_ca: nodes <- queries), each task head, full forward, loss, backward, optimizer.

    MEMCP_EAGER=1 (default): undo torch.compile on the encoder/decoder so per-layer hooks work.
      Memory then differs from the compiled run (eager SDPA may pick another kernel), so
      compare the two runs instead of mixing numbers.
    MEMCP_EAGER=0: keep compile; only the outer checkpoints (forward / loss / backward /
      optimizer) are recorded, because hooks inside a compiled region would change the graph.
    MEMCP_STEPS: how many steps to record after the first (default 3).
    """

    def __init__(self, out_dir: str = "/prof", steps: int | None = None):
        self.eager = os.environ.get("MEMCP_EAGER", "1") != "0"
        self.steps = steps or int(os.environ.get("MEMCP_STEPS", "3"))
        self.out_file = Path(out_dir) / f"mem_checkpoints_{'eager' if self.eager else 'compiled'}.txt"
        self.events: list[tuple[str, float, float]] = []
        self.handles = []
        self.t0 = 0.0

    # -- recording ---------------------------------------------------------------------------
    def mark(self, label: str):
        torch.cuda.synchronize()
        self.events.append((label, torch.cuda.memory_allocated() / GIB, torch.cuda.max_memory_allocated() / GIB))
        torch.cuda.reset_peak_memory_stats()

    def _hook(self, label: str):
        def post(module, args, output):
            self.mark(label)

        return post

    # -- setup -------------------------------------------------------------------------------
    def on_train_start(self, trainer, pl_module):
        model = pl_module.model
        # outer hooks: MaskFormer itself is never compiled, only its encoder/decoder children
        self.handles.append(model.register_forward_hook(self._hook("full forward done")))
        orig_loss = model.loss

        def loss(*a, **k):
            out = orig_loss(*a, **k)
            self.mark("loss done")
            return out

        model.loss = loss
        self._orig_loss = orig_loss
        self._model = model

        if not self.eager:
            return
        # Callback order: the Compile callback (listed in the config) already compiled the
        # encoder/decoder; drop the compiled call so the child hooks below run eagerly.
        for name in ("encoder", "decoder"):
            mod = getattr(model, name)
            if getattr(mod, "_compiled_call_impl", None) is not None:
                mod._compiled_call_impl = None
        self.handles.append(model.encoder.register_forward_hook(self._hook("encoder done")))
        for i, layer in enumerate(model.decoder.decoder_layers):
            self.handles.append(layer.q_ca.register_forward_hook(self._hook(f"L{i} q_ca (queries<-nodes)")))
            self.handles.append(layer.kv_ca.register_forward_hook(self._hook(f"L{i} kv_ca (nodes<-queries)")))
            self.handles.append(layer.register_forward_hook(self._hook(f"L{i} layer done")))
        for task in model.tasks:
            self.handles.append(task.register_forward_hook(self._hook(f"task {task.name}")))

    def on_train_end(self, trainer, pl_module):
        for h in self.handles:
            h.remove()
        self._model.loss = self._orig_loss

    # -- step boundaries ---------------------------------------------------------------------
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.events = []
        self.t0 = time.time()
        self.mark("step start (weights + batch)")

    def on_before_backward(self, trainer, pl_module, loss):
        self.mark("before backward")

    def on_after_backward(self, trainer, pl_module):
        self.mark("after backward")

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        self.mark("before optimizer step")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.mark("after optimizer step")
        if batch_idx == 0:  # step 0 is warm-up (cudnn autotune / allocator growth)
            return
        self.report(batch_idx, time.time() - self.t0)
        if batch_idx >= self.steps:
            trainer.should_stop = True

    def report(self, batch_idx: int, dt: float):
        lines = [
            f"\n[MemCheckpoints] step {batch_idx} ({'eager' if self.eager else 'compiled'}), {dt:.1f}s",
            f"{'checkpoint':<34}{'allocated':>11}{'delta':>9}{'peak since prev':>17}",
        ]
        prev = 0.0
        overall = max(e[2] for e in self.events)
        for label, alloc, peak in self.events:
            flag = "  <-- step peak" if peak == overall else ""
            lines.append(f"{label:<34}{alloc:>8.2f} GiB{alloc - prev:>+8.2f}{peak:>13.2f} GiB{flag}")
            prev = alloc
        text = "\n".join(lines)
        print(text, flush=True)
        try:
            self.out_file.parent.mkdir(parents=True, exist_ok=True)
            with self.out_file.open("a", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError:
            pass
