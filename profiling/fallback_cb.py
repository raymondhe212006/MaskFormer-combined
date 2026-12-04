import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback

from masksp_cb import TILES, oracle_sort, tile_stats  # same folder (/prof_cb on PYTHONPATH)


@torch.no_grad()
def mask_numbers(mask: torch.Tensor, kv_mask) -> dict[str, float]:
    """Sparsity numbers of one q_ca mask (B, N, M), True = allowed, averaged over the events of the batch.

    density, full_rows (queries attending to every hit), then the fraction of completely empty tiles for each tile
    size, in the hit order as given (raw) and after the best-case reordering (oracle), and the same two for only the
    queries that do not attend to every hit (nonfull).
    """
    acc = defaultdict(list)
    for e in range(mask.shape[0]):
        mk = mask[e]
        if kv_mask is not None:
            mk = mk[:, kv_mask[e].bool()]  # drop padded hits
        full = mk.all(-1)
        acc["density"].append(mk.float().mean().item())
        acc["full_rows"].append(full.float().mean().item())
        srt = oracle_sort(mk)
        sub = mk[~full]
        sub_srt = oracle_sort(sub) if sub.shape[0] > 0 else None
        for tq, tk in TILES:
            name = f"{tq}x{tk}"
            acc[f"empty_raw_{name}"].append(tile_stats(mk, tq, tk)[0])
            acc[f"empty_oracle_{name}"].append(tile_stats(srt, tq, tk)[0])
            if sub_srt is not None:
                acc[f"nonfull_empty_raw_{name}"].append(tile_stats(sub, tq, tk)[0])
                acc[f"nonfull_empty_oracle_{name}"].append(tile_stats(sub_srt, tq, tk)[0])
    return {k: sum(v) / len(v) for k, v in acc.items()}


class FallbackMode(Callback):
    """Choose what a decoder query with an all-false attention mask does in q_ca, and log metrics per epoch.

    FALLBACK_MODE=all (default): unchanged. decoder.unmask_all_false=True, so such a query attends to every hit.
    FALLBACK_MODE=one: such a query attends to ONE hit (hit 0) instead. The softmax stays finite (no NaN) but the
        query gets essentially no information from the hits. Everything else is identical.

    After every epoch one JSON line (epoch, seconds, every logged metric incl. val/*, and the q_ca mask sparsity
    `mask/L<layer>/<number>` measured on the first FALLBACK_MEASURE batches of that epoch, default 2) is appended to
    $FALLBACK_OUT/fallback_<mode>.jsonl so the two modes can be compared with compare_fallback.py.
    The measured batches run the decoder eagerly (the compiled decoder is put back afterwards).
    """

    def __init__(self, out_dir: str = "/prof"):
        self.mode = os.environ.get("FALLBACK_MODE", "all")
        if self.mode not in ("all", "one"):
            raise ValueError(f"FALLBACK_MODE must be 'all' or 'one', got {self.mode!r}")
        self.n_meas = int(os.environ.get("FALLBACK_MEASURE", "2"))
        # FALLBACK_TAG: output goes to fallback_<mode><tag>.jsonl (e.g. _cont), so a continuation doesn't overwrite run 1
        # FALLBACK_EPOCH_OFFSET: added to the logged epoch number (epochs already trained before this warm start)
        # FALLBACK_INIT_CKPT: load only the WEIGHTS from this checkpoint (fresh optimizer and LR schedule)
        self.tag = os.environ.get("FALLBACK_TAG", "")
        self.offset = int(os.environ.get("FALLBACK_EPOCH_OFFSET", "0"))
        self.init_ckpt = os.environ.get("FALLBACK_INIT_CKPT", "")
        self.out_file = Path(out_dir) / f"fallback_{self.mode}{self.tag}.jsonl"
        self.t0 = 0.0
        self.measuring = False
        self._orig = None
        self.acc: dict[str, list[float]] = defaultdict(list)

    def on_fit_start(self, trainer, pl_module):
        dec = pl_module.model.decoder
        print(f"[FallbackMode] mode={self.mode} (decoder.unmask_all_false was {dec.unmask_all_false})", flush=True)
        if self.init_ckpt:
            state = torch.load(self.init_ckpt, map_location="cpu", weights_only=False)["state_dict"]
            print(f"[FallbackMode] warm start, weights from {self.init_ckpt}: {pl_module.load_state_dict(state, strict=False)}", flush=True)
        if self.mode == "one":
            dec.unmask_all_false = False  # read in the decoder forward; set before the first (compiled) call
        for i, layer in enumerate(dec.decoder_layers):
            layer.q_ca.forward = self._wrap(layer.q_ca.forward, i)

    def _wrap(self, orig, layer_idx: int):
        def forward(*args, attn_mask=None, **kwargs):
            if self.mode == "one" and attn_mask is not None and attn_mask.dtype == torch.bool:
                # rows with no allowed hit: allow hit 0 only (no data-dependent control flow, so it compiles)
                empty = ~attn_mask.any(-1, keepdim=True)
                first = torch.zeros_like(attn_mask)
                first[..., 0] = True
                attn_mask = attn_mask | (empty & first)
            if self.measuring and attn_mask is not None and attn_mask.dtype == torch.bool:
                for k, v in mask_numbers(attn_mask.detach(), kwargs.get("kv_mask")).items():
                    self.acc[f"mask/L{layer_idx}/{k}"].append(v)
            return orig(*args, attn_mask=attn_mask, **kwargs)

        return forward

    def on_train_epoch_start(self, trainer, pl_module):
        self.t0 = time.time()
        self.acc = defaultdict(list)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if batch_idx >= self.n_meas:
            return
        dec = pl_module.model.decoder
        self._orig = getattr(dec, "_compiled_call_impl", None)
        if self._orig is not None:
            dec._compiled_call_impl = None  # run eagerly so the python-side measurement is allowed
        self.measuring = True

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.measuring:
            return
        self.measuring = False
        if self._orig is not None:
            pl_module.model.decoder._compiled_call_impl = self._orig

    def on_train_epoch_end(self, trainer, pl_module):
        # runs after the validation loop of this epoch, so callback_metrics holds the train/* and val/* values
        metrics = {}
        for k, v in trainer.callback_metrics.items():
            try:
                metrics[k] = float(v)
            except (TypeError, ValueError):
                pass
        metrics.update({k: sum(v) / len(v) for k, v in self.acc.items()})
        row = {"mode": self.mode, "epoch": trainer.current_epoch + 1 + self.offset, "seconds": round(time.time() - self.t0, 1), "metrics": metrics}
        print(f"[FallbackMode] epoch {row['epoch']} done in {row['seconds']}s, {len(metrics)} metrics", flush=True)
        try:
            self.out_file.parent.mkdir(parents=True, exist_ok=True)
            with self.out_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError:
            pass
