"""
Lightning module for I-JEPA binaural audio pre-training.

Training objective
------------------
  1. context_encoder(visible tokens)     → ctx_embeds   [grad ON]
  2. target_encoder(all tokens, no grad) → tgt_embeds   [EMA copy, grad OFF]
  3. predictor(ctx_embeds, mask pos)     → pred_embeds  [grad ON]
  4. loss = smooth_l1(pred_embeds, layer_norm(tgt_embeds[masked]))

Optimiser updates: context_encoder + predictor only.
Target encoder update: EMA of context_encoder, applied after every training step.
EMA momentum follows a cosine schedule from ema_momentum_start → ema_momentum_end.

After pre-training the context_encoder weights (state_dict prefix "context_encoder.")
can be loaded directly into a BinauralAudioEncoder for downstream fine-tuning,
because both classes share identical submodule names and shapes.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
import lightning as L
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from models.binaural_encoder import BinauralAudioEncoder
from models.ijepa_encoder import IJEPAContextEncoder, Predictor

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "ijepa.yaml"


def _warmup_cosine_lambda(
    warmup_steps: int,
    total_steps: int,
    initial_lr: float,
    base_lr: float,
):
    """Linear warmup from initial_lr → base_lr, then cosine decay → 0."""

    def fn(step: int) -> float:
        if step < warmup_steps:
            return (initial_lr + (base_lr - initial_lr) * step / warmup_steps) / base_lr
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return fn


class IJEPALightningModule(L.LightningModule):
    """I-JEPA pre-training for binaural audio."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG):
        super().__init__()
        self.save_hyperparameters()

        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        ijepa_cfg = cfg["ijepa"]
        train_cfg = cfg["training"]["pretrain"]
        opt_cfg = train_cfg["optimizer"]
        sched_cfg = train_cfg["scheduler"]

        self._mask_ratio = ijepa_cfg["mask_ratio"]
        self._ema_start = ijepa_cfg["ema_momentum_start"]
        self._ema_end = ijepa_cfg["ema_momentum_end"]
        self._total_steps = train_cfg["max_steps"]

        # ── Context encoder (trained via backprop) ──────────────────────
        self.context_encoder = IJEPAContextEncoder(config_path)

        # ── Target encoder (EMA copy, never backprop) ────────────────────
        # BinauralAudioEncoder has the same submodule names/shapes as
        # IJEPAContextEncoder, so state-dict transfer works directly.
        self.target_encoder = BinauralAudioEncoder(config_path)
        self._sync_encoders()           # copy context → target
        self.target_encoder.requires_grad_(False)

        # ── Predictor (trained via backprop) ─────────────────────────────
        pred_cfg = ijepa_cfg["predictor"]
        self.predictor = Predictor(
            dim=pred_cfg["dim"],
            depth=pred_cfg["depth"],
            num_heads=pred_cfg["num_heads"],
            mlp_ratio=pred_cfg.get("mlp_ratio", 4.0),
            max_seq_len=pred_cfg.get("max_seq_len", 1500),
            dropout=pred_cfg.get("dropout", 0.0),
        )

        # Optimizer / scheduler hyper-params stored for configure_optimizers
        self._lr = opt_cfg["lr"]
        self._initial_lr = opt_cfg["initial_lr"]
        self._betas = tuple(opt_cfg["betas"])
        self._weight_decay = opt_cfg["weight_decay"]
        self._warmup_steps = sched_cfg["warmup_steps"]

    # ------------------------------------------------------------------
    # EMA helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _sync_encoders(self):
        """Copy all context encoder weights into the target encoder."""
        self.target_encoder.load_state_dict(
            self.context_encoder.state_dict(), strict=True
        )

    def _current_ema_momentum(self) -> float:
        """Cosine schedule: ema_start (step 0) → ema_end (step max_steps)."""
        # start from ema_start, linearly increase to ema_end
        # update more in the beginning, less in the end
        progress = self.global_step / max(1, self._total_steps)
        cos = (math.cos(math.pi * min(progress, 1.0)) + 1.0) / 2.0  # 1 → 0
        return self._ema_end - (self._ema_end - self._ema_start) * cos

    @torch.no_grad()
    def _ema_update(self):
        #EMA update：target = m × target + (1-m) × context
        m = self._current_ema_momentum()
        ctx_params = dict(self.context_encoder.named_parameters())
        for name, tgt_p in self.target_encoder.named_parameters():
            if name in ctx_params:
                tgt_p.data.mul_(m).add_(ctx_params[name].data, alpha=1.0 - m)

    # ------------------------------------------------------------------
    # Masking
    # ------------------------------------------------------------------

    def _sample_masks(
        self, seq_lens: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """
        Randomly select masked/visible token positions per sample.

        Returns:
            visible_indices: list[B] of sorted LongTensors
            masked_indices:  list[B] of sorted LongTensors
        """
        visible, masked = [], []
        for L in seq_lens:
            L = L.item()
            n_mask = max(1, int(L * self._mask_ratio)) # number of masked tokens
            perm = torch.randperm(L, device=seq_lens.device) # random permutation of token indices
            masked.append(perm[:n_mask].sort().values) # sort the masked indices
            visible.append(perm[n_mask:].sort().values) # sort the visible indices
        return visible, masked

    # ------------------------------------------------------------------
    # Core forward pass (shared by train / val)
    # ------------------------------------------------------------------

    def _shared_step(self, batch: dict) -> torch.Tensor:
        waveform = batch["waveform"]        # [B, 2, T]
        wav_lens = batch.get("wav_lens")    # [B] or None

        # 1. Target encoder: full sequence, stop gradient
        with torch.no_grad():
            target_out, seq_lens = self.target_encoder(waveform, wav_lens)
            # Per-token layer norm stabilises the regression target
            # (same trick used in the original I-JEPA paper)
            target_out = F.layer_norm(target_out, target_out.shape[-1:])

        # 2. Sample masks
        visible_indices, masked_indices = self._sample_masks(seq_lens)

        # 3. Context encoder: visible tokens only
        ctx_embeds, _ = self.context_encoder.encode_visible(
            waveform, wav_lens, visible_indices
        )

        # 4. Predictor: reconstruct masked positions
        pred_embeds = self.predictor(
            ctx_embeds, visible_indices, masked_indices, seq_lens
        )

        # 5. Smooth-L1 loss averaged over samples
        loss = sum(
            F.smooth_l1_loss(pred, target_out[i, masked_indices[i]].detach())
            for i, pred in enumerate(pred_embeds)
        ) / len(pred_embeds)

        return loss

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch: dict, batch_idx: int):
        loss = self._shared_step(batch)
        B = batch["waveform"].size(0)
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=False, batch_size=B)
        self.log("train/ema_momentum", self._current_ema_momentum(),
                 on_step=True, on_epoch=False, batch_size=B)
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        # EMA update happens AFTER the optimiser step
        self._ema_update()

    def validation_step(self, batch: dict, batch_idx: int):
        loss = self._shared_step(batch)
        B = batch["waveform"].size(0)
        self.log("val/loss", loss, prog_bar=True, on_step=False, on_epoch=True,
                 sync_dist=True, batch_size=B)
        return loss

    def configure_optimizers(self):
        # Only context_encoder + predictor are trained via backprop
        params = (
            list(self.context_encoder.parameters())
            + list(self.predictor.parameters())
        )
        optimizer = AdamW(
            params,
            lr=self._lr,
            betas=self._betas,
            weight_decay=self._weight_decay,
        )
        scheduler = LambdaLR(
            optimizer,
            lr_lambda=_warmup_cosine_lambda(
                self._warmup_steps,
                self._total_steps,
                self._initial_lr,
                self._lr,
            ),
        )
        return [optimizer], [{"scheduler": scheduler, "interval": "step", "frequency": 1}]

    def on_save_checkpoint(self, checkpoint):
        if self.logger and hasattr(self.logger, "version") and self.logger.version:
            checkpoint["wandb_run_id"] = self.logger.version
