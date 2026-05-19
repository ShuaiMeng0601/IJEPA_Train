"""Unified WebDataset DataModule for Aura-Hive + BEWO-wds tar shards.

Both datasets store paired .wav (48 kHz binaural) + .json (with "caption" key)
inside tar files. This module loads them with a single pipeline.
"""

from __future__ import annotations

import glob
import io
import json
import os
from typing import Sequence

import lightning as L
import soundfile as sf
import torch
import webdataset as wds
from torch.utils.data import DataLoader 
from transformers import AutoTokenizer


TARGET_FRAMES = 480000  # exactly 10s at 48 kHz


def _decode_sample(sample: dict) -> dict:
    """Decode a raw webdataset sample into (waveform, caption).

    Waveform is trimmed or zero-padded to exactly TARGET_FRAMES (10s @ 48kHz).
    """
    # Decode wav bytes -> torch tensor [channels, frames]
    wav_bytes = sample["wav"]
    audio, _ = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    waveform = torch.from_numpy(audio.T)  # [channels, frames]

    # Trim or pad to exactly 10s
    n_frames = waveform.shape[1]
    if n_frames > TARGET_FRAMES:
        waveform = waveform[:, :TARGET_FRAMES]
    elif n_frames < TARGET_FRAMES:
        waveform = torch.nn.functional.pad(waveform, (0, TARGET_FRAMES - n_frames))

    # Decode json bytes -> dict, extract caption
    meta = json.loads(sample["json"])
    caption = meta["caption"]

    return {"waveform": waveform, "caption": caption}


def _collect_tar_urls(
    tar_dirs: Sequence[str],
) -> list[str]:
    """Gather all .tar paths from a list of directories."""
    urls = []
    for d in tar_dirs:
        found = sorted(glob.glob(f"{d}/*.tar"))
        urls.extend(found)
    return urls



def _make_pipeline(
    tar_dirs: Sequence[str],
    shuffle: bool,
    shuffle_buffer: int = 5000,
    epoch_length: int | None = None,
) -> wds.WebDataset:
    """Build a webdataset pipeline from tar directories."""
    urls = _collect_tar_urls(tar_dirs)
    if not urls:
        raise FileNotFoundError(
            f"No .tar files found in: {tar_dirs}"
        )

    dataset = wds.WebDataset(
        urls,
        nodesplitter=wds.split_by_node,
        shardshuffle=len(urls) if shuffle else False,
    )
    if shuffle:
        dataset = dataset.shuffle(shuffle_buffer)
    dataset = dataset.select(lambda s: "wav" in s and "json" in s)
    dataset = dataset.map(_decode_sample)

    if epoch_length is not None:
        dataset = dataset.with_epoch(epoch_length)

    return dataset


class CollateFn:
    """Picklable collate callable for multi-worker DataLoader.

    Only stores the tokenizer_id string so it can be pickled cheaply.
    The tokenizer is lazily loaded once per worker process.
    """

    def __init__(self, tokenizer_id: str):
        self.tokenizer_id = tokenizer_id
        self._tokenizer = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_id)
        return self._tokenizer

    def __call__(self, batch: list[dict]) -> dict:
        tokenizer = self.tokenizer
        bos_token_id = len(tokenizer)
        eos_token_id = tokenizer.eos_token_id
        pad_token_id = tokenizer.pad_token_id

        wavs = [s["waveform"] for s in batch]
        captions = [s["caption"] for s in batch]

        # All waveforms are already exactly TARGET_FRAMES, just stack
        padded_wavs = torch.stack(wavs)
        wav_lens = [w.shape[1] for w in wavs]

        token_ids_list = []
        token_lens = []
        for cap in captions:
            text_ids = tokenizer.encode(cap, add_special_tokens=False)
            ids = [bos_token_id] + text_ids + [eos_token_id]
            token_lens.append(len(ids))
            token_ids_list.append(torch.tensor(ids, dtype=torch.long))

        max_tok_len = max(token_lens)
        padded_tokens = torch.stack([
            torch.nn.functional.pad(t, (0, max_tok_len - t.shape[0]), value=pad_token_id)
            for t in token_ids_list
        ])

        return {
            "waveform": padded_wavs,
            "wav_lens": torch.tensor(wav_lens, dtype=torch.long),
            "token_ids": padded_tokens,
            "token_lens": torch.tensor(token_lens, dtype=torch.long),
        }


class WdsDataModule(L.LightningDataModule):
    """Lightning DataModule that loads Aura-Hive + BEWO webdataset tar shards."""

    def __init__(
        self,
        train_tar_dirs: list[str],
        val_tar_dirs: list[str],
        tokenizer_id: str,
        batch_size: int = 8,
        num_workers: int = 4,
        pin_memory: bool = True,
        shuffle_buffer: int = 5000,
        prefetch_factor: int = 2,
        epoch_length: int | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.collate_fn = CollateFn(tokenizer_id)

    def setup(self, stage: str | None = None):
        hp = self.hparams
        rank = int(os.environ.get("LOCAL_RANK", 0))

        if stage in ("fit", None):
            self.train_dataset = _make_pipeline(
                hp.train_tar_dirs, shuffle=True,
                shuffle_buffer=hp.shuffle_buffer,
                epoch_length=hp.epoch_length,
            )
            if rank == 0:
                n_train = len(_collect_tar_urls(hp.train_tar_dirs))
                print(f"[WdsDataModule] Train: {n_train} shards")

        if stage in ("fit", "validate", None):
            self.val_dataset = _make_pipeline(
                hp.val_tar_dirs, shuffle=False,
            )
            if rank == 0:
                n_val = len(_collect_tar_urls(hp.val_tar_dirs))
                print(f"[WdsDataModule] Val:   {n_val} shards")

    def train_dataloader(self):
        hp = self.hparams
        return DataLoader(
            self.train_dataset,
            batch_size=hp.batch_size,
            num_workers=hp.num_workers,
            pin_memory=hp.pin_memory,
            persistent_workers=False,
            collate_fn=self.collate_fn,
            drop_last=True,
            prefetch_factor=hp.prefetch_factor if hp.num_workers > 0 else None,
        )

    def val_dataloader(self):
        hp = self.hparams
        return DataLoader(
            self.val_dataset,
            batch_size=hp.batch_size,
            num_workers=hp.num_workers,
            pin_memory=hp.pin_memory,
            persistent_workers=False,
            collate_fn=self.collate_fn,
            prefetch_factor=hp.prefetch_factor if hp.num_workers > 0 else None,
        )
