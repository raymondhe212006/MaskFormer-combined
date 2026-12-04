import os
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.utils._pytree as pytree
from lightning.pytorch.callbacks import Callback


class _Marker(torch.autograd.Function):
    """Identity (a copy) that stamps the time when its gradient flows back through it.

    Wrapping a module's outputs ("out") and inputs ("in") with it brackets the module's
    backward: the first "out" stamp is when the gradient reaches the module, the last "in"
    stamp is when the module has handed the gradient on to its inputs.
    """

    @staticmethod
    def forward(ctx, x, owner, label, call_id, kind):
        ctx.owner, ctx.label, ctx.call_id, ctx.kind = owner, label, call_id, kind
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        ctx.owner.on_marker(ctx.label, ctx.call_id, ctx.kind)
        return grad, None, None, None, None


class TimeCheckpoints(Callback):
    """Time the stages of a training step, to see which one is slowest.

    Every timer synchronizes the GPU before and after it, so the numbers are wall time of that
    stage with nothing overlapping it. This removes the CPU/GPU overlap a normal step enjoys, so
    the total is a little longer than an unprofiled step; compare stages with each other, not
    with the epoch time.

    Top level (these add up to the step, "other" is whatever none of them cover):
      data wait, forward, loss, backward, grad clip + optimizer step.
    Per module (eager only), forward and backward side by side: the input nets, encoder, decoder,
      each decoder layer and its q_ca (queries <- nodes), q_sa, kv_ca (nodes <- queries), the
      dense blocks and the task heads. The backward of a module is measured from the moment its
      output gradient arrives to the moment its input gradients are handed on, so it includes
      everything inside it (a layer's time contains its q_ca, and so on): only the top-level block
      sums to 100%.
    Inside loss: preparing targets, decoder costs, matching (the matcher, usually scipy on the
      CPU), decoder losses, encoder losses.

    TIMECP_EAGER=1 (default): undo torch.compile on the encoder/decoder so per-module hooks work.
      Eager is slower and uses more memory than compiled; use it to rank modules, then check the
      compiled total.
    TIMECP_EAGER=0: keep compile; only the top-level stages and the loss pieces are timed.
    TIMECP_BACKWARD=1 (default, eager only): also time each module's backward. The markers copy
      each module's input/output tensors that need grad, so this adds some memory; set 0 to
      time the forward only.
    TIMECP_SKIP: warm-up steps to leave out of the average (default 2: compile, allocator).
    TIMECP_STEPS: steps to average after the warm-up (default 10).
    """

    TOP = ("forward", "loss", "backward", "grad clip + optimizer step")

    def __init__(self, out_dir: str = "/prof", skip: int | None = None, steps: int | None = None):
        self.eager = os.environ.get("TIMECP_EAGER", "1") != "0"
        self.backward = self.eager and os.environ.get("TIMECP_BACKWARD", "1") != "0"
        self.skip = skip if skip is not None else int(os.environ.get("TIMECP_SKIP", "2"))
        self.steps = steps or int(os.environ.get("TIMECP_STEPS", "10"))
        self.out_file = Path(out_dir) / f"time_checkpoints_{'eager' if self.eager else 'compiled'}.txt"
        self.handles = []
        self.patched = []
        self.acc = defaultdict(float)
        self.calls = defaultdict(int)
        self.start = {}
        self.cid = {}
        self.bw_start = {}
        self.bw_end = {}
        self.records = []
        self.t_step = 0.0
        self.last_end = None
        self.wait = 0.0

    # -- timing ------------------------------------------------------------------------------
    @staticmethod
    def now() -> float:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def _pre(self, label: str):
        def pre(module, args):
            self.start[label] = self.now()

        return pre

    def _post(self, label: str):
        def post(module, args, output):
            self.acc[label] += self.now() - self.start[label]
            self.calls[label] += 1

        return post

    # -- backward markers --------------------------------------------------------------------
    def on_marker(self, label: str, call_id: int, kind: str):
        t = self.now()
        key = (label, call_id)
        if kind == "out":
            self.bw_start[key] = min(self.bw_start.get(key, t), t)
        else:
            self.bw_end[key] = max(self.bw_end.get(key, t), t)

    def _mark(self, tree, label: str, call_id: int, kind: str):
        def f(x):
            if isinstance(x, torch.Tensor) and x.requires_grad and x.is_floating_point():
                return _Marker.apply(x, self, label, call_id, kind)
            return x

        return pytree.tree_map(f, tree)

    def _mark_pre(self, label: str):
        def pre(module, args, kwargs):
            if not torch.is_grad_enabled():
                return None
            self.cid[label] = self.calls[label]
            return self._mark((args, kwargs), label, self.cid[label], "in")

        return pre

    def _mark_post(self, label: str):
        def post(module, args, kwargs, output):
            if not torch.is_grad_enabled():
                return None
            return self._mark(output, label, self.cid.get(label, 0), "out")

        return post

    def hook(self, module, label: str):
        self.handles.append(module.register_forward_pre_hook(self._pre(label)))
        self.handles.append(module.register_forward_hook(self._post(label)))
        if self.backward:
            self.handles.append(module.register_forward_pre_hook(self._mark_pre(label), with_kwargs=True))
            self.handles.append(module.register_forward_hook(self._mark_post(label), with_kwargs=True))

    def wrap(self, obj, name: str, label: str):
        orig = getattr(obj, name)

        def wrapped(*a, **k):
            t = self.now()
            out = orig(*a, **k)
            self.acc[label] += self.now() - t
            self.calls[label] += 1
            return out

        setattr(obj, name, wrapped)
        self.patched.append((obj, name))

    # -- setup -------------------------------------------------------------------------------
    def on_train_start(self, trainer, pl_module):
        model = pl_module.model
        self.handles.append(model.register_forward_pre_hook(self._pre("forward")))
        self.handles.append(model.register_forward_hook(self._post("forward")))
        self.wrap(model, "loss", "loss")
        for method, label in (
            ("_prepare_targets_and_outputs", "loss: prepare targets/outputs"),
            ("_compute_decoder_costs", "loss: decoder costs"),
            ("_match_and_permute_outputs", "loss: matching + permute"),
            ("_compute_decoder_losses", "loss: decoder losses"),
            ("_compute_encoder_losses", "loss: encoder losses"),
        ):
            if hasattr(model, method):
                self.wrap(model, method, label)

        if not self.eager:
            return
        # Callback order: the Compile callback (listed in the config) already compiled the
        # encoder/decoder; drop the compiled call so the child hooks below run eagerly.
        for name in ("encoder", "decoder"):
            mod = getattr(model, name)
            if getattr(mod, "_compiled_call_impl", None) is not None:
                mod._compiled_call_impl = None
        for i, net in enumerate(getattr(model, "input_nets", [])):
            self.hook(net, f"module: input net {i}")
        self.hook(model.encoder, "module: encoder")
        self.hook(model.decoder, "module: decoder")
        for i, layer in enumerate(model.decoder.decoder_layers):
            self.hook(layer, f"  decoder L{i} (whole layer)")
            for attr, what in (
                ("q_ca", "queries<-nodes"),
                ("q_sa", "query self-attn"),
                ("q_dense", "query dense"),
                ("kv_ca", "nodes<-queries"),
                ("kv_dense", "node dense"),
            ):
                if hasattr(layer, attr):
                    self.hook(getattr(layer, attr), f"    decoder L{i} {attr} ({what})")
        for task in model.tasks:
            self.hook(task, f"  task {task.name}")

    def on_train_end(self, trainer, pl_module):
        for h in self.handles:
            h.remove()
        for obj, name in self.patched:
            try:
                delattr(obj, name)
            except AttributeError:
                pass
        self.handles, self.patched = [], []

    # -- step boundaries ---------------------------------------------------------------------
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.t_step = self.now()
        self.wait = self.t_step - self.last_end if self.last_end is not None else 0.0
        self.acc.clear()
        self.calls.clear()
        self.cid.clear()
        self.bw_start.clear()
        self.bw_end.clear()

    def on_before_backward(self, trainer, pl_module, loss):
        self.start["backward"] = self.now()

    def on_after_backward(self, trainer, pl_module):
        self.acc["backward"] = self.now() - self.start["backward"]

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        self.start["grad clip + optimizer step"] = self.now()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        t = self.now()
        self.acc["grad clip + optimizer step"] = t - self.start["grad clip + optimizer step"]
        step = t - self.t_step
        self.last_end = t
        if batch_idx < self.skip:
            return
        bwd, bwd_missing = defaultdict(float), defaultdict(int)
        for key, t0 in self.bw_start.items():
            t1 = self.bw_end.get(key)
            if t1 is None or t1 < t0:
                bwd_missing[key[0]] += 1  # no input of this call needed grad: backward not measurable
            else:
                bwd[key[0]] += t1 - t0
        rec = dict(self.acc)
        rec["_step"] = step
        rec["_wait"] = self.wait
        rec["_calls"] = dict(self.calls)
        rec["_bwd"] = dict(bwd)
        rec["_bwd_missing"] = dict(bwd_missing)
        self.records.append(rec)
        if len(self.records) >= self.steps:
            trainer.should_stop = True
            self.report()

    # -- report ------------------------------------------------------------------------------
    def report(self):
        n = len(self.records)
        mean = lambda key: sum(r.get(key, 0.0) for r in self.records) / n  # noqa: E731
        mean_bwd = lambda key: sum(r["_bwd"].get(key, 0.0) for r in self.records) / n  # noqa: E731
        step = mean("_step")
        backward_total = mean("backward")
        labels = sorted({k for r in self.records for k in r if not k.startswith("_")})
        calls = {k: max(r["_calls"].get(k, 0) for r in self.records) for k in labels}
        other = step - sum(mean(k) for k in self.TOP)

        def row(label, sec, ncalls=None):
            extra = f"  x{ncalls}" if ncalls and ncalls > 1 else ""
            return f"{label:<46}{sec * 1000:>10.1f} ms{100 * sec / step:>7.1f}%{extra}"

        mode = "eager" if self.eager else "compiled"
        lines = [
            f"\n[TimeCheckpoints] {mode}, mean of {n} steps after {self.skip} warm-up: step {step * 1000:.1f} ms",
            f"{'stage':<46}{'time':>13}{'of step':>8}",
            row("data wait (between steps)", mean("_wait")) + "   (not part of the step)",
        ]
        for k in self.TOP:
            lines.append(row(k, mean(k), calls.get(k)))
        lines.append(row("other (unhooked: callbacks, logging, ...)", other))

        mods = [k for k in labels if k.strip().startswith(("module:", "decoder", "task"))]
        loss_parts = [k for k in labels if k.startswith("loss:")]
        if mods:
            lines += [
                "",
                "-- per module: forward and backward (each includes everything inside it; rows overlap) --",
                f"{'module':<46}{'fwd ms':>9}{'bwd ms':>9}{'bwd % of backward':>19}{'bwd/fwd':>9}",
            ]
            for k in sorted(mods, key=lambda k: -(mean(k) + mean_bwd(k))):
                f, b = mean(k), mean_bwd(k)
                missing = any(r["_bwd_missing"].get(k) for r in self.records) and b == 0.0
                if self.backward and not missing:
                    bs = f"{b * 1000:>9.1f}{100 * b / backward_total:>18.1f}%{b / f if f else 0:>9.1f}"
                else:
                    bs = f"{'n/a':>9}{'':>19}{'':>9}"
                nc = f"  x{calls[k]}" if calls[k] > 1 else ""
                lines.append(f"{k:<46}{f * 1000:>9.1f}{bs}{nc}")
        if loss_parts:
            lines += ["", "-- inside loss (these overlap the loss row) --"]
            for k in sorted(loss_parts, key=lambda k: -mean(k)):
                lines.append(row(k, mean(k), calls[k]))
        text = "\n".join(lines)
        print(text, flush=True)
        try:
            self.out_file.parent.mkdir(parents=True, exist_ok=True)
            with self.out_file.open("a", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError:
            pass
