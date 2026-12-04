import os
import time
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback
from torch.profiler import ProfilerActivity, profile, schedule


class ProfileSteps(Callback):
    """Time every step, profile a few warm ones, then stop training.

    Steps 0..skip-1 are untimed warm-up (torch.compile, cuDNN autotune). The next
    `warmup` steps run under the profiler without recording, then `active` steps are
    recorded. Training stops once the profiler has finished.
    """

    def __init__(self, skip: int = 2, warmup: int = 1, active: int = 3, out_dir: str = "/prof", top: int = 25):
        self.skip, self.warmup, self.active, self.top = skip, warmup, active, top
        self.out_dir = Path(out_dir)
        self.prof = None
        self.t_step = None

    def on_train_start(self, trainer, pl_module):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if os.environ.get("PROF_EAGER") == "1":
            # undo torch.compile on the encoder/decoder so ops carry their eager names
            # (aten::bmm, *Backward0, flash/SDPA kernels) instead of fused triton_* kernels
            for name in ("encoder", "decoder"):
                mod = getattr(pl_module.model, name)
                if getattr(mod, "_compiled_call_impl", None) is not None:
                    mod._compiled_call_impl = None
        self.prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(wait=self.skip, warmup=self.warmup, active=self.active, repeat=1),
            record_shapes=True,
            profile_memory=True,
            on_trace_ready=self._on_trace,
        )
        self.prof.start()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        torch.cuda.synchronize()
        self.t_step = time.time()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        torch.cuda.synchronize()
        dt = time.time() - self.t_step
        print(f"[ProfileSteps] step {batch_idx}: {dt:.2f}s, peak mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        self.prof.step()
        if batch_idx + 1 >= self.skip + self.warmup + self.active:
            self.prof.stop()
            trainer.should_stop = True

    def _on_trace(self, prof):
        print("\n[ProfileSteps] top ops by GPU time:", flush=True)
        print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=self.top, max_name_column_width=60), flush=True)
        print("\n[ProfileSteps] top ops by CPU time:", flush=True)
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=self.top, max_name_column_width=60), flush=True)
        trace = self.out_dir / "trace.json"
        prof.export_chrome_trace(str(trace))
        print(f"[ProfileSteps] trace written to {trace}", flush=True)
