import os
from pathlib import Path

import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import Callback

TILES = [(16, 64), (64, 64), (128, 128)]  # (query tile, hit tile); 64x64 = mem-efficient kernel, 128x128 = flex default


def tile_stats(mask: torch.Tensor, tq: int, tk: int) -> tuple[float, float]:
    """mask (N, M) bool, True = allowed. Returns (fraction of tiles with no allowed pair, fraction fully allowed)."""
    n, m = mask.shape
    pn, pm = (-n) % tq, (-m) % tk
    # pad with False: tiles that are entirely padding count as empty (the kernel skips those as well)
    x = F.pad(mask, (0, pm, 0, pn), value=False)
    x = x.view(x.shape[0] // tq, tq, x.shape[1] // tk, tk).permute(0, 2, 1, 3).reshape(-1, tq * tk)
    anyv, allv = x.any(-1), x.all(-1)
    return 1 - anyv.float().mean().item(), allv.float().mean().item()


def oracle_sort(mask: torch.Tensor) -> torch.Tensor:
    """Best-case reordering: sort hits by their first allowed query, then sort queries by their first allowed hit."""
    n, m = mask.shape
    big = torch.iinfo(torch.long).max
    qidx = torch.arange(n, device=mask.device)[:, None].expand(n, m)
    first_q = torch.where(mask, qidx, torch.full_like(qidx, big)).min(0).values  # (M,)
    mask = mask[:, first_q.argsort()]
    hidx = torch.arange(m, device=mask.device)[None, :].expand(n, m)
    first_h = torch.where(mask, hidx, torch.full_like(hidx, big)).min(1).values  # (N,)
    return mask[first_h.argsort()]


def _quant(v: torch.Tensor, bits: int) -> torch.Tensor:
    """Quantise a float tensor to integers in [0, 2**bits - 1] over its own range."""
    hi = (1 << bits) - 1
    lo_v, hi_v = v.min(), v.max()
    return ((v - lo_v) / (hi_v - lo_v + 1e-9) * hi).long().clamp(0, hi)


def _spread2(x: torch.Tensor) -> torch.Tensor:  # 16-bit -> every other bit
    x = x & 0x0000FFFF
    x = (x | (x << 8)) & 0x00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F
    x = (x | (x << 2)) & 0x33333333
    x = (x | (x << 1)) & 0x55555555
    return x


def _spread3(x: torch.Tensor) -> torch.Tensor:  # 10-bit -> every third bit
    x = x & 0x000003FF
    x = (x | (x << 16)) & 0xFF0000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    x = (x | (x << 2)) & 0x09249249
    return x


def sort_variants(keys: dict[str, torch.Tensor], seed: int = 0) -> dict[str, torch.Tensor]:
    """Orderings of the hits (permutations) from per-hit features, each shape (M,). A particle's hits form a narrow cone in
    (eta, phi) across all calorimeter layers, so a space-filling curve over (eta, phi) should keep them together."""
    out: dict[str, torch.Tensor] = {}
    m = next(iter(keys.values())).shape[0]
    if "eta" in keys and "phi" in keys:
        eq, pq = _quant(keys["eta"], 16), _quant(keys["phi"], 16)
        out["morton(eta,phi)"] = (_spread2(eq) | (_spread2(pq) << 1)).argsort()
        out["phi,eta"] = (pq * 65536 + eq).argsort()
        out["eta,phi"] = (eq * 65536 + pq).argsort()
    if all(a in keys for a in "xyz"):
        qx, qy, qz = (_quant(keys[a], 10) for a in "xyz")
        out["morton(x,y,z)"] = (_spread3(qx) | (_spread3(qy) << 1) | (_spread3(qz) << 2)).argsort()
    g = torch.Generator(device="cpu").manual_seed(seed)
    out["random"] = torch.randperm(m, generator=g).to(next(iter(keys.values())).device)  # control: no locality at all
    return out


class MaskSparsity(Callback):
    """Measure how many tiles of the decoder q_ca attention mask (queries x hits) are completely empty.

    That is the fraction a block-sparse kernel (flex-attention BlockMask or a custom kernel) could skip.
    Reported per decoder layer, for the order the hits arrive in and for an oracle reordering
    (best case: hits grouped by the query that owns them), at several tile sizes.
    """

    def __init__(self, out_dir: str = "/prof"):
        # MASKSP_EPOCH: last measurement, taken during this (0-based) epoch, i.e. after that many full epochs; training
        #   stops there. A checkpoint is saved after every full epoch before it (out_dir/ckpt/after_epoch<N>.ckpt).
        # MASKSP_EVERY=1: also measure after each earlier epoch (1..MASKSP_EPOCH), not just at the end.
        # MASKSP_BATCHES: how many consecutive batches to measure (the first batch of epoch 0 is skipped as warm-up).
        self.epoch = int(os.environ.get("MASKSP_EPOCH", "0"))
        self.epochs = set(range(1, self.epoch + 1)) if os.environ.get("MASKSP_EVERY", "0") == "1" and self.epoch > 0 else {self.epoch}
        self.n_batches = int(os.environ.get("MASKSP_BATCHES", "2"))
        self.out_file = Path(out_dir) / "mask_sparsity.txt"
        self.ckpt_dir = Path(out_dir) / "ckpt"
        self._orig_compiled = None
        self.rows: dict[int, str] = {}
        self.handles = []
        self.armed = False
        self.keys: dict[str, torch.Tensor] = {}
        self._keys_printed = False

    def _hit_keys(self, inputs) -> dict[str, torch.Tensor]:
        """Per-hit features (B, M) from the batch inputs, used to try real hit orderings."""
        if not self._keys_printed:
            self._keys_printed = True
            shapes = {k: tuple(v.shape) for k, v in inputs.items() if torch.is_tensor(v) and k.startswith("node_")}
            print(f"[MaskSparsity] node input tensors in the batch: {shapes}", flush=True)
        keys: dict[str, torch.Tensor] = {}
        eta = next((inputs[k] for k in ("node_eta", "node_raw_eta") if k in inputs), None)
        phi = inputs.get("node_phi")
        if phi is None and "node_sinphi" in inputs and "node_cosphi" in inputs:
            phi = torch.atan2(inputs["node_sinphi"], inputs["node_cosphi"])
        if eta is not None and phi is not None and eta.dim() == 2 and eta.shape == phi.shape:
            keys["eta"], keys["phi"] = eta.float(), phi.float()
        for a in "xyz":
            v = inputs.get(f"node_raw_{a}")
            if v is not None and v.dim() == 2:
                keys[a] = v.float()
        return keys

    def on_train_start(self, trainer, pl_module):
        # Validation is off, so callbacks monitoring `val/loss` (EarlyStopping, ModelCheckpoint) raise at the end of
        # every epoch, which would kill a multi-epoch run after epoch 0. Drop them for this measurement run.
        from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

        drop = (EarlyStopping, ModelCheckpoint)
        kept = [cb for cb in trainer.callbacks if not isinstance(cb, drop)]
        print(f"[MaskSparsity] dropped {len(trainer.callbacks) - len(kept)} val-monitoring callbacks", flush=True)
        trainer.callbacks = kept  # new list: the hook loop currently iterating the old one is unaffected
        # MASKSP_CKPT: load these weights (a file saved by this callback) and measure on the first batches, no retraining.
        ckpt = os.environ.get("MASKSP_CKPT")
        if ckpt:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
            print(f"[MaskSparsity] loaded weights from {ckpt}: {pl_module.load_state_dict(state, strict=False)}", flush=True)

        # With the flex skip decoder, q_ca receives a BlockMask instead of the boolean mask this callback measures.
        # Switch every decoder attention to the dense-mask torch backend so the decoder passes plain bool masks.
        dec = pl_module.model.decoder
        if hasattr(dec, "decoder_layers"):
            from hepattn.models.attention import Attention

            for m in dec.modules():
                if isinstance(m, Attention):
                    m.set_backend("torch", torch_compile=False)
            dec.attn_type = "torch"
            for layer in dec.decoder_layers:
                layer.attn_type = "torch"
            print("[MaskSparsity] decoder switched to the dense-mask torch backend for measuring", flush=True)

    def _measuring(self, trainer, batch_idx: int) -> bool:
        first = 1 if trainer.current_epoch == 0 else 0
        return trainer.current_epoch in self.epochs and first <= batch_idx < first + self.n_batches

    def _hook(self, i: int):
        def pre(module, args, kwargs):
            mask = kwargs.get("attn_mask")
            if not self.armed or mask is None or not torch.is_tensor(mask) or mask.dtype != torch.bool:
                return
            kv_mask = kwargs.get("kv_mask")
            self.rows[i] = self.describe(i, mask.detach(), kv_mask)

        return pre

    @torch.no_grad()
    def describe(self, i: int, mask: torch.Tensor, kv_mask) -> str:
        b, n, m = mask.shape
        out = [f"layer {i}: mask (B={b}, queries N={n}, hits M={m})"]
        dens, dens_valid, rows_full, rows_empty = [], [], [], []
        per_tile = {t: [[], [], [], []] for t in TILES}  # empty, full, oracle empty, oracle full
        part_tile = {t: [[], []] for t in TILES}  # same, but only queries that do NOT see every hit: empty, oracle empty
        part_dens, part_rows = [], []
        live_tile = {t: [[], []] for t in TILES}  # live rows only (queries seeing >= 1 hit): empty, oracle empty
        live_rows, live_dens = [], []
        keyed_tile: dict[str, dict] = {}  # live rows only, hits sorted by a real per-hit key: name -> tile -> [empty fraction]
        key_note = ""
        for e in range(b):
            mk = mask[e]
            if kv_mask is not None:
                valid = kv_mask[e].bool()
                mk = mk[:, valid]  # drop padded hits
            dens.append(mask[e].float().mean().item())
            dens_valid.append(mk.float().mean().item())
            rows_full.append(mk.all(-1).float().mean().item())
            rows_empty.append((~mk.any(-1)).float().mean().item())
            keep = ~mk.all(-1)  # drop queries that attend everywhere (the unmask_all_false fallback)
            part_rows.append(keep.float().mean().item())
            sub = mk[keep]
            part_dens.append(sub.float().mean().item() if sub.numel() else 0.0)
            if sub.shape[0] > 0:
                sub_srt = oracle_sort(sub)
                for t in TILES:
                    part_tile[t][0].append(tile_stats(sub, *t)[0])
                    part_tile[t][1].append(tile_stats(sub_srt, *t)[0])
            # row compaction: drop queries that see no hit, then measure tiles on what a kernel would really run
            live = mk.any(-1)
            live_rows.append(live.float().mean().item())
            sub_live = mk[live]
            if sub_live.shape[0] > 0:
                live_dens.append(sub_live.float().mean().item())
                sub_live_srt = oracle_sort(sub_live)
                for t in TILES:
                    live_tile[t][0].append(tile_stats(sub_live, *t)[0])
                    live_tile[t][1].append(tile_stats(sub_live_srt, *t)[0])
                # same live rows, hits reordered by real features (what a dataset-level sort could do)
                if self.keys:
                    ev = {k: v[e].to(mk.device) for k, v in self.keys.items()}
                    if kv_mask is not None:
                        ev = {k: v[valid] for k, v in ev.items()} if all(v.shape[0] == valid.shape[0] for v in ev.values()) else {}
                    if ev and next(iter(ev.values())).shape[0] == sub_live.shape[1]:
                        for name, perm in sort_variants(ev).items():
                            for t in TILES:
                                keyed_tile.setdefault(name, {t2: [] for t2 in TILES})[t].append(tile_stats(sub_live[:, perm], *t)[0])
                    else:
                        key_note = "hit features do not line up with the mask columns; real-key sorts skipped"
                else:
                    key_note = "no eta/phi found in the batch inputs; real-key sorts skipped"
            srt = oracle_sort(mk)
            for t in TILES:
                ea, fa = tile_stats(mk, *t)
                eo, fo = tile_stats(srt, *t)
                for lst, v in zip(per_tile[t], (ea, fa, eo, fo)):
                    lst.append(v)
        mean = lambda xs: sum(xs) / len(xs)
        out.append(f"  density (allowed pairs): {mean(dens_valid):.3%}   queries that see ALL hits: {mean(rows_full):.1%}   queries that see none: {mean(rows_empty):.1%}")
        out.append(f"  {'tile (q x hit)':<16}{'empty tiles':>13}{'full tiles':>12}{'| oracle-sorted: empty':>24}{'full':>8}")
        for t in TILES:
            ea, fa, eo, fo = (mean(x) for x in per_tile[t])
            out.append(f"  {t[0]:>4} x {t[1]:<9}{ea:>12.1%}{fa:>12.1%}{eo:>22.1%}{fo:>10.1%}")
        out.append(f"  -- only the {mean(part_rows):.1%} of queries that do NOT attend to every hit (fallback / full rows left out) --")
        out.append(f"  density among them: {mean(part_dens):.3%}  (= about {mean(part_dens) * m:.0f} of {m} hits per query)")
        out.append(f"  {'tile (q x hit)':<16}{'empty tiles':>13}{'| oracle-sorted: empty':>24}")
        for t in TILES:
            if part_tile[t][0]:
                out.append(f"  {t[0]:>4} x {t[1]:<9}{mean(part_tile[t][0]):>12.1%}{mean(part_tile[t][1]):>22.1%}")
        if live_dens:
            out.append(f"  -- after row compaction: only the {mean(live_rows):.1%} of queries that see >= 1 hit (empty rows dropped) --")
            out.append(f"  density among them: {mean(live_dens):.3%}  (= about {mean(live_dens) * m:.0f} of {m} hits per query)")
            out.append(f"  {'tile (q x hit)':<16}{'empty tiles':>13}{'| oracle-sorted: empty':>24}")
            for t in TILES:
                if live_tile[t][0]:
                    out.append(f"  {t[0]:>4} x {t[1]:<9}{mean(live_tile[t][0]):>12.1%}{mean(live_tile[t][1]):>22.1%}")
            if keyed_tile:
                names = list(keyed_tile)
                out.append("  -- same live rows, hits reordered by a real key; empty tiles (higher = more to skip) --")
                out.append(f"  {'tile (q x hit)':<16}{'arrival':>9}" + "".join(f"{n:>18}" for n in names) + f"{'oracle':>9}")
                for t in TILES:
                    row = f"  {t[0]:>4} x {t[1]:<9}{mean(live_tile[t][0]):>9.1%}"
                    row += "".join(f"{mean(keyed_tile[n][t]):>18.1%}" for n in names)
                    out.append(row + f"{mean(live_tile[t][1]):>9.1%}")
            elif key_note:
                out.append(f"  -- real-key sorts: {key_note} --")
        else:
            out.append("  -- after row compaction: no query sees any hit --")
        return "\n".join(out)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.rows = {}
        self.armed = self._measuring(trainer, batch_idx)
        if not self.armed:
            return
        inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
        self.keys = self._hit_keys(inputs) if isinstance(inputs, dict) else {}
        # the decoder runs compiled during training; run it eagerly for the measured batches so the hooks fire
        dec = pl_module.model.decoder
        self._orig_compiled = getattr(dec, "_compiled_call_impl", None)
        if self._orig_compiled is not None:
            dec._compiled_call_impl = None
        for i, layer in enumerate(dec.decoder_layers):
            self.handles.append(layer.q_ca.register_forward_pre_hook(self._hook(i), with_kwargs=True))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.armed:
            return
        for h in self.handles:
            h.remove()
        self.handles = []
        text = f"\n[MaskSparsity] decoder q_ca attention mask, epoch {trainer.current_epoch}, batch {batch_idx}\n"
        text += "\n".join(self.rows[k] for k in sorted(self.rows))
        print(text, flush=True)
        try:
            with self.out_file.open("a", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError:
            pass
        first = 1 if trainer.current_epoch == 0 else 0
        if batch_idx == first + self.n_batches - 1:
            if trainer.current_epoch >= self.epoch:
                trainer.should_stop = True
            elif self._orig_compiled is not None:  # more training follows: put the compiled decoder back
                pl_module.model.decoder._compiled_call_impl = self._orig_compiled

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.current_epoch >= self.epoch:  # the last epoch is only entered to measure and is cut short
            return
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = self.ckpt_dir / f"after_epoch{trainer.current_epoch + 1}.ckpt"
        trainer.save_checkpoint(str(path))
        print(f"[MaskSparsity] saved {path}", flush=True)
