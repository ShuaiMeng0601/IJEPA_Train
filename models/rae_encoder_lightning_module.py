"""Lightning module for the RAE binaural encoder + spatial caption decoder."""

from __future__ import annotations

import math

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from models.binaural_encoder import BinauralAudioEncoder
from models.spatial_caption_decoder import SpatialCaptionDecoder


def _warmup_cosine_lambda(
    warmup_steps: int,
    total_steps: int,
    initial_lr: float,
    base_lr: float,
):
    """Linear warmup from *initial_lr* to *base_lr*, then cosine decay to zero."""

    def fn(step: int) -> float:
        if step < warmup_steps:
            return (initial_lr + (base_lr - initial_lr) * step / warmup_steps) / base_lr
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return fn


class RepEncoderLightningModule(L.LightningModule):
    """End-to-end binaural encoder + spatial caption decoder."""

    # Encoder downsampler always operates at 50 Hz (hop=960 at 48 kHz)
    ENCODER_HOP = 960

    def __init__(self, config_path: str):
        super().__init__()
        self.save_hyperparameters()

        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        train_cfg = cfg["training"]["finetune"]
        opt_cfg = train_cfg["optimizer"]
        sched_cfg = train_cfg["scheduler"]
        demo_cfg = train_cfg["demo"]
        data_cfg = cfg["data"]

        self.encoder = BinauralAudioEncoder(config_path=config_path)
        self.decoder = SpatialCaptionDecoder(config_path=config_path)

        self._num_frozen_steps = self.encoder.num_frozen_steps
        if self._num_frozen_steps > 0:
            self.encoder.freeze_layers()

        self.loss_fn = torch.nn.CrossEntropyLoss(ignore_index=self.decoder.pad_token_id)
        self.num_generate_samples = demo_cfg["num_demos"]
        self.sample_rate = data_cfg["sample_rate"]

        # ── Auxiliary mel reconstruction ──
        mel_cfg = train_cfg.get("aux_mel", {})
        self._aux_mel_weight = mel_cfg.get("weight", 0.0)
        if self._aux_mel_weight > 0:
            mel_n_fft = mel_cfg.get("n_fft", 3840)
            mel_bins = mel_cfg.get("mel_bins", 256)
            import torchaudio
            self._mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=data_cfg["sample_rate"],
                n_fft=mel_n_fft,
                hop_length=self.ENCODER_HOP,  # 960 → 50 Hz
                n_mels=mel_bins,
                power=2.0,
            )
            enc_dim = cfg["encoder"]["output_dim"]
            mel_out_dim = 2 * mel_bins  # stereo: L and R concat
            self.mel_head = nn.Sequential(
                nn.Linear(enc_dim, enc_dim),
                nn.GELU(),
                nn.Linear(enc_dim, mel_out_dim),
            )

        # Store optimizer / scheduler config for configure_optimizers
        self._lr = opt_cfg["lr"]
        self._initial_lr = opt_cfg["initial_lr"]
        self._betas = tuple(opt_cfg["betas"])
        self._weight_decay = opt_cfg["weight_decay"]
        self._warmup_steps = sched_cfg["warmup_steps"]
        self._total_train_steps = train_cfg["max_steps"]

    def forward(self, waveform, wav_lens, token_ids, token_lens):
        encoder_out, encoder_seq_lens = self.encoder(waveform, wav_lens=wav_lens)
        logits = self.decoder(encoder_out, encoder_seq_lens, token_ids, token_lens)
        return logits

    @torch.no_grad()
    def _mel_target(self, waveform: torch.Tensor) -> torch.Tensor:
        """Compute log-mel spectrogram target at 50Hz.

        Args:
            waveform: [B, 2, T]
        Returns:
            [B, L, 2*mel_bins]  (L = T/960)
        """
        B, C, T = waveform.shape
        L_target = T // self.ENCODER_HOP
        mel = self._mel_transform(waveform.reshape(B * C, T))  # [B*2, mel_bins, L']
        mel = torch.log1p(mel)
        mel = mel[:, :, :L_target]  # trim to exact length
        mel = mel.reshape(B, C, mel.size(1), L_target)  # [B, 2, mel_bins, L]
        mel = mel.permute(0, 3, 1, 2).reshape(B, L_target, C * mel.size(2))  # [B, L, 2*mel_bins]
        return mel.detach().float()

    def _shared_step(self, batch: dict):
        waveform = batch["waveform"]
        wav_lens = batch["wav_lens"]
        token_ids = batch["token_ids"]
        token_lens = batch["token_lens"]

        input_ids = token_ids[:, :-1]
        target_ids = token_ids[:, 1:]
        input_lens = (token_lens - 1).clamp(min=1)

        encoder_out, encoder_seq_lens = self.encoder(waveform, wav_lens=wav_lens)
        logits = self.decoder(encoder_out, encoder_seq_lens, input_ids, input_lens)

        caption_loss = self.loss_fn(logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1))

        extras = {}
        if self._aux_mel_weight > 0:
            mel_target = self._mel_target(waveform)  # [B, L, 2*mel_bins]
            # Align lengths (encoder may pad/trim differently)
            L_enc = encoder_out.size(1)
            L_mel = mel_target.size(1)
            L = min(L_enc, L_mel)
            mel_pred = self.mel_head(encoder_out[:, :L])  # [B, L, 2*mel_bins]
            mel_recon_loss = F.mse_loss(mel_pred, mel_target[:, :L])
            loss = caption_loss + self._aux_mel_weight * mel_recon_loss
            extras["mel_recon_loss"] = mel_recon_loss.detach()
        else:
            loss = caption_loss

        extras["caption_loss"] = caption_loss.detach()
        return loss, extras

    def on_train_batch_start(self, batch, batch_idx):
        if self._num_frozen_steps > 0 and self.global_step == self._num_frozen_steps:
            self.encoder.unfreeze_layers()
            self.print(f"Step {self.global_step}: unfreezing encoder transformer layers")

    def training_step(self, batch: dict, batch_idx: int):
        loss, extras = self._shared_step(batch)
        B = batch["waveform"].size(0)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=False, batch_size=B)
        for k, v in extras.items():
            self.log(f"train/{k}", v, prog_bar=True, on_step=True, on_epoch=False, batch_size=B)
        return loss

    def validation_step(self, batch: dict, batch_idx: int):
        loss, extras = self._shared_step(batch)
        B = batch["waveform"].size(0)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True,
                 sync_dist=True, batch_size=B)
        for k, v in extras.items():
            self.log(f"val/{k}", v, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=B)

        if batch_idx == 0 and self.num_generate_samples > 0 and self.global_rank == 0:
            self._log_generated_captions(batch)

        return loss

    def _log_generated_captions(self, batch: dict):
        n = min(self.num_generate_samples, batch["waveform"].size(0))
        waveform = batch["waveform"][:n]
        wav_lens = batch["wav_lens"][:n]
        token_ids = batch["token_ids"][:n]

        encoder_out, encoder_seq_lens = self.encoder(waveform, wav_lens=wav_lens)
        generated = self.decoder.generate(
            encoder_out, encoder_seq_lens, max_new_tokens=64, temperature=0.0,
        )
        pred_texts = self.decoder.decode_tokens(generated)
        ref_texts = self.decoder.decode_tokens(token_ids)

        if self.logger:
            import wandb

            columns = ["idx", "audio", "reference", "generated"]
            rows = []
            for i, (ref, pred) in enumerate(zip(ref_texts, pred_texts)):
                frames = wav_lens[i].item()
                wav_np = waveform[i, :, :frames].float().cpu().numpy().T  # [frames, 2]
                audio = wandb.Audio(wav_np, sample_rate=self.sample_rate, caption=ref)
                rows.append([i, audio, ref, pred])

            self.logger.experiment.log(
                {"val/captions": wandb.Table(columns=columns, data=rows)},
                step=self.global_step,
            )

    def configure_optimizers(self):
        trainable_params = [p for p in self.parameters() if p.requires_grad]

        optimizer = AdamW(
            trainable_params,
            lr=self._lr,
            betas=self._betas,
            weight_decay=self._weight_decay,
        )

        scheduler = LambdaLR(
            optimizer,
            lr_lambda=_warmup_cosine_lambda(
                warmup_steps=self._warmup_steps,
                total_steps=self._total_train_steps,
                initial_lr=self._initial_lr,
                base_lr=self._lr,
            ),
        )

        return [optimizer], [{"scheduler": scheduler, "interval": "step", "frequency": 1}]

    def on_save_checkpoint(self, checkpoint):
        if self.logger and hasattr(self.logger, "version") and self.logger.version:
            checkpoint["wandb_run_id"] = self.logger.version
