"""Training script for the RAE binaural encoder."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from lightning import Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger, CSVLogger

from data.bewo_dataset import BEWODataModule
from data.wds_dataset import WdsDataModule
from models.rae_encoder_lightning_module import RepEncoderLightningModule
torch.set_float32_matmul_precision('medium')

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "config.yaml"


def main():
    parser = argparse.ArgumentParser(description="Train RAE binaural encoder")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG),
                        help="Path to the unified config YAML.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    train_cfg = cfg["training"]["finetune"]
    ckpt_cfg = cfg.get("checkpoint", {})
    wandb_cfg = cfg.get("wandb", {})

    # ---- data ----
    loader_type = data_cfg.get("loader", "bewo")
    if loader_type == "wds":
        dm = WdsDataModule(
            train_tar_dirs=data_cfg["train_tar_dirs"],
            val_tar_dirs=data_cfg["val_tar_dirs"],
            tokenizer_id=cfg["decoder"]["tokenizer_id"],
            batch_size=train_cfg["batch_size"],
            num_workers=data_cfg["num_workers"],
            pin_memory=data_cfg["pin_memory"],
            shuffle_buffer=data_cfg.get("shuffle_buffer", 5000),
            prefetch_factor=data_cfg.get("prefetch_factor", 2),
            epoch_length=data_cfg.get("epoch_length"),
        )
    else:
        dm = BEWODataModule(
            data_root=data_cfg["data_root"],
            annotation_root=data_cfg["annotation_root"],
            tokenizer_id=cfg["decoder"]["tokenizer_id"],
            sample_rate=data_cfg["sample_rate"],
            batch_size=train_cfg["batch_size"],
            num_workers=data_cfg["num_workers"],
            pin_memory=data_cfg["pin_memory"],
            persistent_workers=data_cfg.get("persistent_workers", True),
            prefetch_factor=data_cfg.get("prefetch_factor", 2),
        )

    # ---- model ----
    model = RepEncoderLightningModule(config_path=args.config)

    # ---- resume vs pretrained logic ----
    ckpt_path = ckpt_cfg.get("ckpt_path")           # Lightning full resume
    pretrained_ckpt = ckpt_cfg.get("pretrained_ckpt_path")  # non-strict weight init
    ijepa_ckpt = ckpt_cfg.get("ijepa_pretrained_ckpt")      # I-JEPA pre-trained encoder
    run_id = None

    if ckpt_path:
        # Full resume — checkpoint must match model exactly
        meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        run_id = meta.get("wandb_run_id")
        del meta
    elif ijepa_ckpt:
        # Load only the encoder from an I-JEPA checkpoint.
        # I-JEPA saves the encoder under the "context_encoder.*" prefix.
        # Strip that prefix and load into model.encoder (BinauralAudioEncoder).
        ckpt = torch.load(ijepa_ckpt, map_location="cpu", weights_only=False)
        state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        encoder_state = {
            k[len("context_encoder."):]: v
            for k, v in state_dict.items()
            if k.startswith("context_encoder.")
        }
        missing, unexpected = model.encoder.load_state_dict(encoder_state, strict=True)
        print(f"[init] Loaded I-JEPA pre-trained encoder from: {ijepa_ckpt}")
        if missing:
            print(f"[init] Missing encoder keys ({len(missing)}): {missing}")
        if unexpected:
            print(f"[init] Unexpected encoder keys ({len(unexpected)}): {unexpected}")
        del ckpt, state_dict, encoder_state
    elif pretrained_ckpt:
        # Load pretrained weights non-strictly (allows new modules like mel_head)
        ckpt = torch.load(pretrained_ckpt, map_location="cpu", weights_only=False)
        state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"[init] Loaded pretrained weights from: {pretrained_ckpt}")
        if missing:
            print(f"[init] Missing keys ({len(missing)}): {missing}")
        if unexpected:
            print(f"[init] Unexpected keys ({len(unexpected)}): {unexpected}")
        del ckpt, state_dict

    wandb_kwargs = dict(
        project=wandb_cfg.get("project"),
        save_dir=wandb_cfg.get("save_dir"),
    )
    if run_id:
        wandb_kwargs.update(id=run_id, resume="allow")
    else:
        wandb_kwargs["name"] = wandb_cfg.get("run_name")
    tag = wandb_cfg.get("run_name") or "encoder"
    wandb_logger = WandbLogger(**wandb_kwargs)
    csv_logger = CSVLogger(save_dir=cfg["wandb"]["save_dir"], name=tag)

    # ---- callbacks ----
    ckpt_dir = ckpt_cfg.get("dir")
    callbacks = [
        ModelCheckpoint(
            monitor="val_loss",
            mode="min",
            save_top_k=1,
            dirpath=ckpt_dir,
            filename=f"rae-encoder-{tag}-best",
            auto_insert_metric_name=False,
            enable_version_counter=False,
        ),
        ModelCheckpoint(
            monitor=None,
            save_top_k=1,
            dirpath=ckpt_dir,
            filename=f"rae-encoder-{tag}-running",
            auto_insert_metric_name=False,
            enable_version_counter=False,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    # ---- trainer ----
    trainer = Trainer(
        max_steps=train_cfg["max_steps"],
        val_check_interval=train_cfg["val_check_interval"],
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
