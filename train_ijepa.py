"""Pre-training script for I-JEPA binaural audio encoder.

Usage:
    python train_ijepa.py --config configs/ijepa.yaml

Data loaders
------------
  loader: "bewo"   — BEWODataModule (local WAV + JSONL annotations).
                     Token fields in the batch are ignored; only waveform is used.
  loader: "wds"    — WebDataset shards (audio only, no captions needed).

After pre-training, load the context encoder into BinauralAudioEncoder:
    ckpt = torch.load("ijepa-best.ckpt")
    state = {k[len("context_encoder."):]: v
             for k, v in ckpt["state_dict"].items()
             if k.startswith("context_encoder.")}
    encoder = BinauralAudioEncoder(config_path)
    encoder.load_state_dict(state)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from lightning import Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger, CSVLogger

from models.ijepa_lightning_module import IJEPALightningModule

torch.set_float32_matmul_precision("medium")

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "ijepa.yaml"


# ---------------------------------------------------------------------------
# Audio-only DataModule for WDS shards (no captions needed)
# ---------------------------------------------------------------------------

class _AudioOnlyCollate:
    def __call__(self, batch: list[dict]) -> dict:
        wavs = torch.stack([s["waveform"] for s in batch])
        return {"waveform": wavs}


class AudioOnlyWdsDataModule:
    """Thin wrapper around the WDS pipeline that strips caption fields."""

    def __new__(cls, train_tar_dirs, val_tar_dirs, batch_size,
                num_workers, pin_memory, shuffle_buffer, prefetch_factor, epoch_length):
        from data.wds_dataset import _make_pipeline, _collect_tar_urls
        import lightning as L
        import torch.utils.data as tud

        collate = _AudioOnlyCollate()

        class _DM(L.LightningDataModule):
            def setup(self, stage=None):
                import os
                rank = int(os.environ.get("LOCAL_RANK", 0))
                if stage in ("fit", None):
                    self.train_ds = _make_pipeline(
                        train_tar_dirs, shuffle=True,
                        shuffle_buffer=shuffle_buffer,
                        epoch_length=epoch_length,
                    )
                    if rank == 0:
                        print(f"[AudioOnlyWdsDataModule] Train shards: "
                              f"{len(_collect_tar_urls(train_tar_dirs))}")
                if stage in ("fit", "validate", None):
                    self.val_ds = _make_pipeline(val_tar_dirs, shuffle=False)
                    if rank == 0:
                        print(f"[AudioOnlyWdsDataModule] Val shards: "
                              f"{len(_collect_tar_urls(val_tar_dirs))}")

            def train_dataloader(self):
                return tud.DataLoader(
                    self.train_ds, batch_size=batch_size,
                    num_workers=num_workers, pin_memory=pin_memory,
                    persistent_workers=False, drop_last=True,
                    collate_fn=collate,
                    prefetch_factor=prefetch_factor if num_workers > 0 else None,
                )

            def val_dataloader(self):
                vw = min(num_workers, 1)
                return tud.DataLoader(
                    self.val_ds, batch_size=batch_size,
                    num_workers=vw, pin_memory=pin_memory,
                    persistent_workers=False,
                    collate_fn=collate,
                    prefetch_factor=prefetch_factor if vw > 0 else None,
                )

        return _DM()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="I-JEPA binaural audio pre-training")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG),
                        help="Path to ijepa.yaml config.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    train_cfg = cfg["training"]["pretrain"]
    ckpt_cfg = cfg.get("checkpoint", {})
    wandb_cfg = cfg.get("wandb", {})

    # ── Data ──────────────────────────────────────────────────────────────
    loader_type = data_cfg.get("loader", "bewo")

    if loader_type == "wds":
        dm = AudioOnlyWdsDataModule(
            train_tar_dirs=data_cfg["train_tar_dirs"],
            val_tar_dirs=data_cfg["val_tar_dirs"],
            batch_size=train_cfg["batch_size"],
            num_workers=data_cfg.get("num_workers", 4),
            pin_memory=data_cfg.get("pin_memory", True),
            shuffle_buffer=data_cfg.get("shuffle_buffer", 5000),
            prefetch_factor=data_cfg.get("prefetch_factor", 2),
            epoch_length=data_cfg.get("epoch_length"),
        )
    else:
        # BEWO DataModule: batch contains {waveform, wav_lens, token_ids, token_lens}.
        # The lightning module only reads "waveform" and "wav_lens", so caption
        # fields are safely ignored.
        from data.bewo_dataset import BEWODataModule
        dm = BEWODataModule(
            data_root=data_cfg["data_root"],
            annotation_root=data_cfg["annotation_root"],
            tokenizer_id=cfg["decoder"]["tokenizer_id"],
            sample_rate=data_cfg["sample_rate"],
            batch_size=train_cfg["batch_size"],
            num_workers=data_cfg.get("num_workers", 4),
            pin_memory=data_cfg.get("pin_memory", True),
            persistent_workers=data_cfg.get("persistent_workers", False),
            prefetch_factor=data_cfg.get("prefetch_factor", 2),
        )

    # ── Model ─────────────────────────────────────────────────────────────
    model = IJEPALightningModule(config_path=args.config)

    # ── Resume ────────────────────────────────────────────────────────────
    ckpt_path = ckpt_cfg.get("ckpt_path")
    run_id = None
    if ckpt_path:
        meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        run_id = meta.get("wandb_run_id")
        del meta

    # ── Logger ────────────────────────────────────────────────────────────
    wandb_kwargs = dict(
        project=wandb_cfg.get("project", "AURA-IJEPA"),
        save_dir=wandb_cfg.get("save_dir", "."),
    )
    if run_id:
        wandb_kwargs.update(id=run_id, resume="allow")
    else:
        wandb_kwargs["name"] = wandb_cfg.get("run_name")
    tag = wandb_cfg.get("run_name", "ijepa")
    wandb_logger = WandbLogger(**wandb_kwargs)
    csv_logger = CSVLogger(save_dir=cfg["wandb"]["save_dir"], name=tag)

    # ── Callbacks ─────────────────────────────────────────────────────────
    ckpt_dir = ckpt_cfg.get("dir", ".")
    callbacks = [
        ModelCheckpoint(
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            dirpath=ckpt_dir,
            filename=f"ijepa-{tag}-best",
            auto_insert_metric_name=False,
            enable_version_counter=False,
        ),
        ModelCheckpoint(
            monitor=None,
            save_top_k=1,
            dirpath=ckpt_dir,
            filename=f"ijepa-{tag}-running",
            auto_insert_metric_name=False,
            enable_version_counter=False,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    # ── Trainer ───────────────────────────────────────────────────────────
    trainer = Trainer(
        max_steps=train_cfg["max_steps"],
        val_check_interval=train_cfg.get("val_check_interval", 1000),
        accumulate_grad_batches=train_cfg.get("accumulate_grad_batches", 1),
        logger=[wandb_logger, csv_logger],
        callbacks=callbacks,
        accelerator=train_cfg.get("accelerator", "gpu"),
        precision=train_cfg.get("precision", "bf16-mixed"),
        devices=train_cfg.get("devices"),
        strategy=train_cfg.get("strategy", "ddp"),
        gradient_clip_val=train_cfg.get("gradient_clip_val", 1.0),
    )

    trainer.fit(model, datamodule=dm, ckpt_path=ckpt_path)


if __name__ == "__main__":
    main()
