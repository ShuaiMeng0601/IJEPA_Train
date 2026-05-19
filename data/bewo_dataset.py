from __future__ import annotations

import json
import os

import lightning as L
import soundfile as sf
import torch
import torchaudio.functional as AF
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

SUBSET_REGISTRY: dict[str, dict] = {
    "SS": {
        "audio_outer": "BEWO_SS_Audio_v1/BEWO_SS_Audio_v1",
        "train_jsonl": ["audiocaps_single_train.jsonl", "full_single.jsonl"],
        "val_jsonl": ["audiocaps_single_val.jsonl"],
        "audio_subdir": {
            "audiocaps_single_train.jsonl": "audiocaps_single_train",
            "audiocaps_single_val.jsonl": "audiocaps_single_val",
            "full_single.jsonl": "full_single",
        },
    },
    "SD": {
        "audio_outer": "BEWO_SD_Audio_v1/BEWO_SD_Audio_v1",
        "train_jsonl": ["audiocaps_move_train.jsonl", "full_move.jsonl"],
        "val_jsonl": ["audiocaps_move_val.jsonl"],
        "audio_subdir": {
            "audiocaps_move_train.jsonl": "audiocaps_move_train",
            "audiocaps_move_val.jsonl": "audiocaps_move_val",
            "full_move.jsonl": "full_move",
        },
    },
    "DS": {
        "audio_outer": "BEWO_DS_Audio_v1/BEWO_DS_Audio_v1",
        "train_jsonl": ["audiocaps_double_train.jsonl", "full_double.jsonl"],
        "val_jsonl": ["audiocaps_double_val.jsonl"],
        "audio_subdir": {
            "audiocaps_double_train.jsonl": "audiocaps_double_train",
            "audiocaps_double_val.jsonl": "audiocaps_double_val",
            "full_double.jsonl": "full_double",
        },
    },
    "Mix": {
        "audio_outer": "BEWO_Mix_Audio_v1/BEWO_Mix_Audio_v1",
        "train_jsonl": ["audiocaps_train_mix.jsonl", "full_mix.jsonl"],
        "val_jsonl": ["audiocaps_val_mix.jsonl"],
        "audio_subdir": {
            "audiocaps_train_mix.jsonl": "audiocaps_train_mix",
            "audiocaps_val_mix.jsonl": "audiocaps_val_mix",
            "full_mix.jsonl": "full_mix",
        },
    },
}


class BEWODataset(Dataset):
    """BEWO-1M binaural audio + spatial caption dataset."""

    def __init__(
        self,
        samples: list[dict],
        tokenizer: AutoTokenizer,
        target_sr: int = 48000,
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.target_sr = target_sr
        self.pad_token_id = tokenizer.pad_token_id
        self.eos_token_id = tokenizer.eos_token_id
        self.bos_token_id = len(tokenizer)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        for attempt in range(10):
            entry = self.samples[(idx + attempt) % len(self.samples)]
            audio_path = entry["audio_path"]
            caption = entry["caption"]
            try:
                wav, sr = sf.read(audio_path, dtype="float32")
            except Exception:
                continue

            wav = torch.from_numpy(wav.T)  # [channels, frames]

            if sr != self.target_sr:
                wav = AF.resample(wav, sr, self.target_sr)

            wav_len = wav.shape[1]

            text_ids = self.tokenizer.encode(caption, add_special_tokens=False)
            token_ids = [self.bos_token_id] + text_ids + [self.eos_token_id]
            token_len = len(token_ids)
            token_ids = torch.tensor(token_ids, dtype=torch.long)

            return wav, wav_len, token_ids, token_len

        raise RuntimeError(f"Failed to load 10 consecutive samples starting at idx {idx}")

    def collate_fn(self, batch: list[tuple]) -> dict:
        wavs, wav_lens, token_ids, token_lens = zip(*batch)

        max_wav_len = max(wav_lens)
        padded_wavs = torch.stack([
            torch.nn.functional.pad(w, (0, max_wav_len - w.shape[1]))
            for w in wavs
        ])

        max_tok_len = max(token_lens)
        padded_tokens = torch.stack([
            torch.nn.functional.pad(t, (0, max_tok_len - t.shape[0]), value=self.pad_token_id)
            for t in token_ids
        ])

        return {
            "waveform": padded_wavs,
            "wav_lens": torch.tensor(wav_lens, dtype=torch.long),
            "token_ids": padded_tokens,
            "token_lens": torch.tensor(token_lens, dtype=torch.long),
        }


def _build_samples(
    data_root: str,
    annotation_root: str,
    jsonl_keys: str,
    subsets: list[str] | None = None,
) -> list[dict]:
    """Parse JSONL files and resolve audio paths.

    Args:
        data_root: root of BEWO-1M audio data.
        annotation_root: flat directory containing filtered JSONL files.
        jsonl_keys: ``"train_jsonl"`` or ``"val_jsonl"``.
        subsets: list of subset names to include (e.g. ["DS"]).
                 If None, all subsets in SUBSET_REGISTRY are used.
    """
    samples: list[dict] = []
    registry = SUBSET_REGISTRY
    if subsets is not None:
        registry = {k: v for k, v in SUBSET_REGISTRY.items() if k in subsets}

    for subset_cfg in registry.values():
        audio_base = os.path.join(data_root, subset_cfg["audio_outer"])

        for jsonl_name in subset_cfg[jsonl_keys]:
            jsonl_path = os.path.join(annotation_root, jsonl_name)
            if not os.path.isfile(jsonl_path):
                continue
            audio_subdir = subset_cfg["audio_subdir"][jsonl_name]
            audio_dir = os.path.join(audio_base, audio_subdir)

            with open(jsonl_path) as f:
                for line in f:
                    entry = json.loads(line)
                    audio_path = os.path.join(audio_dir, entry["audio_name"] + ".wav")
                    samples.append({
                        "audio_path": audio_path,
                        "caption": entry["caption"],
                    })
    return samples


class BEWODataModule(L.LightningDataModule):
    """Lightning DataModule for BEWO-1M."""

    def __init__(
        self,
        data_root: str,
        annotation_root: str,
        tokenizer_id: str,
        sample_rate: int = 48000,
        batch_size: int = 8,
        num_workers: int = 4,
        pin_memory: bool = True,
        persistent_workers: bool = True,
        prefetch_factor: int = 2,
        subsets: list[str] | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)

    def setup(self, stage: str | None = None):
        hp = self.hparams
        common = dict(tokenizer=self.tokenizer, target_sr=hp.sample_rate)

        if stage in ("fit", None):
            train_samples = _build_samples(hp.data_root, hp.annotation_root, "train_jsonl", hp.subsets)
            self.train_dataset = BEWODataset(samples=train_samples, **common)
            print(f"[BEWODataModule] Train samples: {len(train_samples):,}")

        if stage in ("fit", "validate", None):
            val_samples = _build_samples(hp.data_root, hp.annotation_root, "val_jsonl", hp.subsets)
            self.val_dataset = BEWODataset(samples=val_samples, **common)
            print(f"[BEWODataModule] Val samples:   {len(val_samples):,}")

    def _dataloader_kwargs(self) -> dict:
        hp = self.hparams
        return dict(
            batch_size=hp.batch_size,
            num_workers=hp.num_workers,
            pin_memory=hp.pin_memory,
            persistent_workers=hp.persistent_workers and hp.num_workers > 0,
            prefetch_factor=hp.prefetch_factor if hp.num_workers > 0 else None,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            collate_fn=self.train_dataset.collate_fn,
            drop_last=True,
            **self._dataloader_kwargs(),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            shuffle=False,
            collate_fn=self.val_dataset.collate_fn,
            **self._dataloader_kwargs(),
        )


# ---------------------------------------------------------------------------
# Audio-only dataset & datamodule (for decoder training, no tokenizer needed)
# ---------------------------------------------------------------------------

class BEWOAudioOnlyDataset(Dataset):
    """BEWO-1M audio-only dataset — skips caption tokenization."""

    def __init__(self, samples: list[dict], target_sr: int = 48000):
        # Filter to samples whose audio file actually exists
        self.samples = [s for s in samples if os.path.isfile(s["audio_path"])]
        self.target_sr = target_sr

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        audio_path = self.samples[idx]["audio_path"]
        wav, sr = sf.read(audio_path, dtype="float32")
        wav = torch.from_numpy(wav.T)  # [2, T]
        if sr != self.target_sr:
            wav = AF.resample(wav, sr, self.target_sr)
        return wav

    @staticmethod
    def collate_fn(batch: list[torch.Tensor]) -> dict:
        max_len = max(w.shape[1] for w in batch)
        padded = torch.stack([
            torch.nn.functional.pad(w, (0, max_len - w.shape[1]))
            for w in batch
        ])
        return {"waveform": padded}


class BEWOAudioOnlyDataModule(L.LightningDataModule):
    """Lightning DataModule for decoder training (audio only, no captions)."""

    def __init__(
        self,
        data_root: str,
        annotation_root: str,
        sample_rate: int = 48000,
        batch_size: int = 8,
        num_workers: int = 4,
        pin_memory: bool = True,
        persistent_workers: bool = False,
        prefetch_factor: int = 2,
        subsets: list[str] | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()

    def setup(self, stage: str | None = None):
        hp = self.hparams

        if stage in ("fit", None):
            train_samples = _build_samples(hp.data_root, hp.annotation_root, "train_jsonl", hp.subsets)
            self.train_dataset = BEWOAudioOnlyDataset(train_samples, hp.sample_rate)
            print(f"[BEWOAudioOnlyDataModule] Train samples: {len(self.train_dataset):,}")

        if stage in ("fit", "validate", None):
            val_samples = _build_samples(hp.data_root, hp.annotation_root, "val_jsonl", hp.subsets)
            self.val_dataset = BEWOAudioOnlyDataset(val_samples, hp.sample_rate)
            print(f"[BEWOAudioOnlyDataModule] Val samples:   {len(self.val_dataset):,}")

    def _loader_kwargs(self) -> dict:
        hp = self.hparams
        return dict(
            batch_size=hp.batch_size,
            num_workers=hp.num_workers,
            pin_memory=hp.pin_memory,
            persistent_workers=hp.persistent_workers and hp.num_workers > 0,
            prefetch_factor=hp.prefetch_factor if hp.num_workers > 0 else None,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            collate_fn=BEWOAudioOnlyDataset.collate_fn,
            drop_last=True,
            **self._loader_kwargs(),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            shuffle=False,
            collate_fn=BEWOAudioOnlyDataset.collate_fn,
            **self._loader_kwargs(),
        )
