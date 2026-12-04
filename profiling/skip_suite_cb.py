"""End-to-end checks of the flex block-skip decoder on a real batch and checkpoint (Lightning callback).

Runs once, on the first training batch, then stops the run. Stages (env SUITE_STAGES, default "compare,perf"):

  compare  Same weights, same batch, torch backend (dense masks, the reference) vs flex block-skip backend, per tile size:
             - every floating tensor of the model outputs (per layer / task), max relative error on finite entries
             - every loss term and the total loss
             - gradients of the total loss for all parameters (worst offenders, count of non-finite gradients)
           Note: the mask for layer i+1 is a threshold of layer i's logits, so tiny numeric differences can flip a few
           mask entries and compound; compare layer 0 tightly and later layers loosely. Matching (Hungarian) can also
           change the loss legitimately if a cost differs slightly.
  perf     Forward + loss + backward wall time, per-decoder-layer forward time and peak GPU memory, torch backend vs
           flex per tile size (eager decoder; flex attention itself is compiled via attn_kwargs.torch_compile).

Env: SUITE_CKPT (path of a Lightning checkpoint to load, e.g. /prof/ckpt/after_epoch4.ckpt), SUITE_TILES ("16x64,128x128"),
     SUITE_ITERS (timed iterations, 5), SUITE_WARMUP (2), SUITE_TOL (5e-2), SUITE_THRESH (mask logit threshold for the
     agreement stat, default -2.197 = logit(0.1), the toy config's pred_threshold).
Output: console + /prof/skip_suite_model.txt
"""

import copy
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.utils._pytree as pytree
from lightning.fabric.utilities.apply_func import move_data_to_device
from lightning.pytorch.callbacks import Callback

import hepattn.models.skip_decoder as skip_decoder
from hepattn.models.attention import Attention

LINES: list[str] = []


def out(msg: str = "") -> None:
    LINES.append(msg)
    print(msg, flush=True)


def clone_tree(obj):
    return pytree.tree_map(lambda t: t.clone() if torch.is_tensor(t) else copy.copy(t), obj)


def flatten(obj, prefix=""):
    if torch.is_tensor(obj):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}/{k}" if prefix else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{prefix}[{i}]")


def total_loss(losses):
    return sum(t for _, t in flatten(losses))


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    """max|a-b| / max|b| over entries where both are finite."""
    ok = torch.isfinite(a.float()) & torch.isfinite(b.float())
    if not ok.any():
        return 0.0
    a, b = a.float()[ok], b.float()[ok]
    return ((a - b).abs().max() / (b.abs().max() + 1e-6)).item()


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    """||a-b|| / ||b|| over entries where both are finite. Far less noisy than a max-based error on tiny tensors."""
    ok = torch.isfinite(a.float()) & torch.isfinite(b.float())
    if not ok.any():
        return 0.0
    a, b = a.float()[ok], b.float()[ok]
    return ((a - b).norm() / (b.norm() + 1e-12)).item()


@contextmanager
def backend(dec, name: str):
    """Temporarily switch every decoder attention (and the decoder's own skip logic) to `name`."""
    attns = [m for m in dec.modules() if isinstance(m, Attention)]
    saved = [(m, m.attn, m.attn_type) for m in attns]
    saved_dec = dec.attn_type
    saved_layers = [(layer, layer.attn_type) for layer in dec.decoder_layers]
    try:
        if name != "flex":
            for m in attns:
                m.set_backend(name)
        dec.attn_type = name
        for layer in dec.decoder_layers:
            layer.attn_type = name
        yield
    finally:
        for m, fn, t in saved:
            m.attn, m.attn_type = fn, t
        dec.attn_type = saved_dec
        for layer, t in saved_layers:
            layer.attn_type = t


@contextmanager
def tile_override(tile):
    """Make the decoder's build_sparse_ca use `tile` instead of its hard-coded sizes."""
    orig = skip_decoder.build_sparse_ca
    skip_decoder.build_sparse_ca = lambda a, q, kv, tx, ty: orig(a, q, kv, tile[0], tile[1])
    try:
        yield
    finally:
        skip_decoder.build_sparse_ca = orig


class SkipSuite(Callback):
    def __init__(self, out_dir: str = "/prof"):
        self.stages = set(os.environ.get("SUITE_STAGES", "layers,compare,perf").split(","))
        self.ckpt = os.environ.get("SUITE_CKPT", "")
        self.tiles = [tuple(int(v) for v in t.split("x")) for t in os.environ.get("SUITE_TILES", "128x128").split(",")]
        self.iters = int(os.environ.get("SUITE_ITERS", "5"))
        self.warmup = int(os.environ.get("SUITE_WARMUP", "2"))
        self.tol = float(os.environ.get("SUITE_TOL", "5e-2"))
        self.thresh = float(os.environ.get("SUITE_THRESH", "-2.197"))
        self.out_file = Path(out_dir) / "skip_suite_model.txt"
        self.done = False

    def on_train_start(self, trainer, pl_module):
        from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

        trainer.callbacks = [cb for cb in trainer.callbacks if not isinstance(cb, (EarlyStopping, ModelCheckpoint))]
        if self.ckpt:
            state = torch.load(self.ckpt, map_location="cpu", weights_only=False)["state_dict"]
            res = pl_module.load_state_dict(state, strict=False)
            out(f"[SkipSuite] loaded {self.ckpt}: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
            if res.missing_keys or res.unexpected_keys:
                out(f"  missing (first 5): {res.missing_keys[:5]}  unexpected (first 5): {res.unexpected_keys[:5]}")

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self.done:
            return
        self.done = True
        try:
            self.run(trainer, pl_module, batch)
        except Exception:  # noqa: BLE001
            import traceback

            out("[SkipSuite] ERROR\n" + traceback.format_exc())
        try:
            self.out_file.write_text("\n".join(LINES), encoding="utf-8")
        except OSError:
            pass
        trainer.should_stop = True

    # ------------------------------------------------------------------------------------------------------------
    def forward_loss(self, model, inputs, targets, backward: bool):
        torch.manual_seed(0)
        model.zero_grad(set_to_none=True)
        inputs, targets = clone_tree(inputs), clone_tree(targets)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(inputs)
            outputs, targets, losses = model.loss(outputs, targets)
            loss = total_loss(losses)
        if backward:
            loss.backward()
        return outputs, losses, loss

    def run(self, trainer, pl_module, batch):
        model = pl_module.model
        dec = model.decoder
        if not isinstance(dec, skip_decoder.SkipMaskFormerDecoder) and not hasattr(dec, "decoder_layers"):
            out("[SkipSuite] model.decoder is not the skip decoder; check the yaml class_path")
            return
        inputs, targets = move_data_to_device(batch, pl_module.device)
        pl_module.eval()
        orig_compiled = getattr(dec, "_compiled_call_impl", None)
        if orig_compiled is not None:  # the decoder is torch.compiled in training; run it eagerly here
            dec._compiled_call_impl = None
        try:
            out(f"[SkipSuite] tiles {self.tiles}, tol {self.tol}, stages {sorted(self.stages)}")
            if "layers" in self.stages:
                self.layers(model, dec, inputs, targets)
            if "compare" in self.stages:
                self.compare(model, inputs, targets)
            if "perf" in self.stages:
                self.perf(model, dec, inputs, targets)
        finally:
            if orig_compiled is not None:
                dec._compiled_call_impl = orig_compiled
            pl_module.train()

    # ------------------------------------------------------------------------------------------------------------
    def capture_layer_inputs(self, model, dec, inputs, targets):
        """Run the torch backend once and record, for every decoder layer, the exact arguments it was called with."""
        captured, hooks = {}, []
        for i, layer in enumerate(dec.decoder_layers):
            def pre(_m, args, kwargs, i=i):
                captured[i] = (
                    tuple(t.detach().clone() if torch.is_tensor(t) else t for t in args),
                    {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()},
                )

            hooks.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        try:
            with backend(dec, "torch"), torch.no_grad():
                self.forward_loss(model, inputs, targets, backward=False)
        finally:
            for h in hooks:
                h.remove()
        return captured

    def layers(self, model, dec, inputs, targets):
        """Each decoder layer on its real inputs and its real mask, torch vs flex. Because both backends get identical
        inputs, discrete decisions (mask thresholds, matching) cannot diverge: this isolates the attention path."""
        out("\n=== LAYERS: every decoder layer on its real captured inputs/masks, torch (reference) vs flex ===")
        out("errors are ||a-b||/||truth|| against an fp32 (no autocast) torch run of the same layer. Both the bf16 torch layer")
        out("and the bf16 flex layer are approximations of it; flex is flagged only if its error > 2 x torch's error + 1e-3.")
        out("(Some gradients, e.g. k_norm.bias, are analytically ~0 -- softmax ignores a constant added to all keys -- so")
        out("torch and flex both show error ~1 there; that is rounding noise, not a flex problem, and is not flagged.)")
        cap = self.capture_layer_inputs(model, dec, inputs, targets)
        all_ok = True
        for tile in self.tiles:
            out(f"\n--- tile {tile[0]}x{tile[1]} ---")
            for i, layer in enumerate(dec.decoder_layers):
                args, kw = cap[i]
                q0, kv0 = args[0], args[1]
                dense = kw.get("attn_mask")
                if dense is None:
                    out(f"layer {i}: no attention mask (skipped)")
                    continue
                g = torch.Generator(device=q0.device).manual_seed(7)
                wq = torch.randn(q0.shape, device=q0.device, generator=g)
                wk = torch.randn(kv0.shape, device=q0.device, generator=g)

                def run(mode, fp32=False, layer=layer, q0=q0, kv0=kv0, kw=kw, dense=dense, wq=wq, wk=wk):
                    q, kv = q0.clone().requires_grad_(), kv0.clone().requires_grad_()
                    layer.zero_grad(set_to_none=True)
                    kwargs = dict(kw)
                    if mode == "flex":
                        bm, bm_t = skip_decoder.build_sparse_ca(dense, kw.get("q_mask"), kw.get("kv_mask"), tile[0], tile[1])
                        kwargs.update(attn_mask=bm, attn_mask_transpose=bm_t, q_mask=None, kv_mask=None)
                    with backend(dec, mode), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not fp32):
                        qo, kvo = layer(q, kv, **kwargs)
                    ok_q, ok_k = torch.isfinite(qo.detach()), torch.isfinite(kvo.detach())
                    ((qo.float() * wq)[ok_q].sum() + (kvo.float() * wk)[ok_k].sum()).backward()
                    grads = {n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None}
                    return dict(q_out=qo.detach(), kv_out=kvo.detach(), dq_in=q.grad, dkv_in=kv.grad, **{f"p:{n}": v for n, v in grads.items()})

                truth, ref, got = run("torch", fp32=True), run("torch"), run("flex")
                # error of each bf16 implementation against the fp32 truth; flex must be about as good as torch is
                rows = [(rel_l2(got[k], truth[k]), rel_l2(ref[k], truth[k]), k) for k in truth if k in got and k in ref]
                nonfinite = sum(int((~torch.isfinite(v)).sum()) for v in got.values())
                flagged = [r for r in rows if r[0] > 2 * r[1] + 1e-3]
                rows.sort(key=lambda r: r[0], reverse=True)
                head = {k: (e, et) for e, et, k in rows if not k.startswith("p:")}
                worst_p = next(((e, et, k) for e, et, k in rows if k.startswith("p:")), None)
                summary = ", ".join(f"{k} {e:.2g}/{et:.2g}" for k, (e, et) in head.items())
                if worst_p:
                    summary += f", worst param {worst_p[0]:.2g}/{worst_p[1]:.2g} ({worst_p[2][2:]})"
                ok = not flagged and nonfinite == 0
                all_ok &= ok
                out(f"[{'PASS' if ok else 'FAIL'}] layer {i} (flex err / torch err, both vs fp32): {summary}; non-finite {nonfinite}; flagged {len(flagged)}")
                if flagged:
                    out(f"      first flagged: {flagged[0][2]} (flex {flagged[0][0]:.3g}, torch {flagged[0][1]:.3g})")
        out(f"[{'PASS' if all_ok else 'FAIL'}] LAYERS overall")

    # ------------------------------------------------------------------------------------------------------------
    def compare(self, model, inputs, targets):
        out("\n=== COMPARE: torch backend (reference) vs flex block-skip ===")
        out("Each error is ||a-b||/||b|| (relative L2). 'noise' is the same number for two runs of the SAME torch reference:")
        out("bf16, flash-varlen backward atomics and scatter ops are not bit-reproducible, so flex only has to match the")
        out("reference as well as the reference matches itself (flagged if error > max(0.05, 3 x noise)).")
        with backend(model.decoder, "torch"):
            o_ref, l_ref, loss_ref = self.forward_loss(model, inputs, targets, backward=True)
            g_ref = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            o_ref2, l_ref2, loss_ref2 = self.forward_loss(model, inputs, targets, backward=True)
            g_ref2 = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        out(f"reference total loss {loss_ref.item():.6g} (second reference run {loss_ref2.item():.6g})")
        fr, fr2 = dict(flatten(o_ref)), dict(flatten(o_ref2))

        def verdict(rows, what):
            """rows: (flex_err, noise_err, name). Flag entries clearly worse than the reference's own noise."""
            rows.sort(reverse=True)
            flagged = [r for r in rows if r[0] > max(0.05, 3 * r[1])]
            out(f"{what}: {len(rows)} compared; worst 6 (flex err / noise):")
            for e, nz, k in rows[:6]:
                out(f"    {e:.3g} / {nz:.3g}  {k}")
            out(f"[INFO] {what}: {len(flagged)} differ beyond the reference's own noise" + (f" (first: {flagged[0][2]})" if flagged else "")
                + " -- informational only: bf16 differences flip a few mask entries and the matching then diverges; LAYERS is the correctness check")

        for tile in self.tiles:
            out(f"\n--- tile {tile[0]}x{tile[1]} ---")
            with tile_override(tile):
                o_f, l_f, loss_f = self.forward_loss(model, inputs, targets, backward=True)
            g_f = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            ff = dict(flatten(o_f))

            rows = []
            nonfinite_total = 0
            for k in sorted(set(fr) & set(ff) & set(fr2)):
                a, b, b2 = ff[k], fr[k], fr2[k]
                if a.shape != b.shape or not a.dtype.is_floating_point:
                    continue
                rows.append((rel_l2(a, b), rel_l2(b2, b), k))
                nonfinite_total += int((~torch.isfinite(a)).sum())
            out(f"[{'PASS' if nonfinite_total == 0 else 'FAIL'}] flex outputs finite (non-finite entries: {nonfinite_total})")
            verdict(rows, "outputs")

            for k in sorted(set(fr) & set(ff)):
                if k.endswith("_logit") and fr[k].dim() == 3 and fr[k].shape == ff[k].shape and "mask" in k:
                    agree = ((fr[k] > self.thresh) == (ff[k] > self.thresh)).float().mean().item()
                    out(f"    mask agreement {agree:.5f}  {k}")

            lr, lf, lr2 = dict(flatten(l_ref)), dict(flatten(l_f)), dict(flatten(l_ref2))
            tot = abs(loss_f.item() - loss_ref.item()) / (abs(loss_ref.item()) + 1e-6)
            tot_noise = abs(loss_ref2.item() - loss_ref.item()) / (abs(loss_ref.item()) + 1e-6)
            out(f"total loss flex {loss_f.item():.6g} vs ref {loss_ref.item():.6g}: rel diff {tot:.3g} (noise {tot_noise:.3g})")
            diffs = sorted(((abs(lf[k].item() - lr[k].item()) / (abs(lr[k].item()) + 1e-6), k) for k in lr if k in lf), reverse=True)
            for e, k in diffs[:3]:
                out(f"    {e:.3g}  {k}  ({lf[k].item():.5g} vs {lr[k].item():.5g})")
            out(f"[{'PASS' if tot < max(self.tol, 3 * tot_noise) else 'FAIL'}] total loss within tol {self.tol}")

            rows = [(rel_l2(g_f[n], g_ref[n]), rel_l2(g_ref2[n], g_ref[n]), n) for n in g_ref if n in g_f and n in g_ref2]
            nonfinite = [n for n, g in g_f.items() if not torch.isfinite(g).all()]
            out(f"[{'PASS' if not nonfinite else 'FAIL'}] flex gradients finite (non-finite params: {len(nonfinite)} {nonfinite[:3]})")
            verdict(rows, "gradients")
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------------------------------------------------
    def timed_step(self, model, dec, inputs, targets):
        layer_t = [0.0] * len(dec.decoder_layers)
        starts = {}
        hooks = []
        for i, layer in enumerate(dec.decoder_layers):
            def pre(_m, _a, i=i):
                torch.cuda.synchronize()
                starts[i] = time.perf_counter()

            def post(_m, _a, _o, i=i):
                torch.cuda.synchronize()
                layer_t[i] += time.perf_counter() - starts[i]

            hooks += [layer.register_forward_pre_hook(pre), layer.register_forward_hook(post)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.forward_loss(model, inputs, targets, backward=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        for h in hooks:
            h.remove()
        return dt, layer_t

    def bench(self, model, dec, inputs, targets):
        for _ in range(self.warmup):
            self.timed_step(model, dec, inputs, targets)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        steps, layers = [], []
        for _ in range(self.iters):
            dt, lt = self.timed_step(model, dec, inputs, targets)
            steps.append(dt)
            layers.append(lt)
        peak = torch.cuda.max_memory_allocated() / 2**30
        mean_layers = [1000 * sum(col) / len(col) for col in zip(*layers)]
        return 1000 * sum(steps) / len(steps), mean_layers, peak

    def perf(self, model, dec, inputs, targets):
        out(f"\n=== PERF: forward+loss+backward, {self.warmup} warm-up + {self.iters} timed iterations ===")
        out("(per-layer = decoder layer forward only; includes GPU syncs; eager decoder)")
        table = []
        with backend(dec, "torch"):
            table.append(("torch (dense mask)", *self.bench(model, dec, inputs, targets)))
        for tile in self.tiles:
            with tile_override(tile):
                table.append((f"flex {tile[0]}x{tile[1]}", *self.bench(model, dec, inputs, targets)))
        out(f"{'backend':<22}{'step ms':>10}{'peak GiB':>10}   decoder layer fwd ms")
        base = table[0][1]
        for name, ms, layers, peak in table:
            out(f"{name:<22}{ms:>10.1f}{peak:>10.2f}   " + " ".join(f"{x:7.1f}" for x in layers) + f"   ({base / ms:.2f}x vs torch)")
