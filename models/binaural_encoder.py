from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

from modules.downsampler import DownSampler
from modules.downsampler_stft import DownSamplerSTFT

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "config.yaml"


class SinusoidsPositionEmbedding(nn.Module):
    """Sinusoidal positional embedding (identical to Qwen's implementation)."""

    def __init__(self, length, channels, max_timescale=10000):
        super().__init__()
        if channels % 2 != 0:
            raise ValueError("SinusoidsPositionEmbedding needs even channels input")
        import numpy as np
        log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2).float())
        scaled_time = torch.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
        self.register_buffer(
            "positional_embedding",
            torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1),
            persistent=False,
        )

    def forward(self, seqlen: int):
        return self.positional_embedding[:seqlen, :]


class BinauralAudioEncoder(nn.Module):
    """
    Binaural audio encoder that chains:
      1. DownSampler: [B, 2, T] -> [B, 768, L]   (random init, trainable)
      2. Linear projection: 768 -> 1280            (random init, trainable)
      3. Sinusoidal positional embedding            (pretrained init, trainable)
      4. Nx Qwen3OmniMoeAudioEncoderLayer           (pretrained or random init, trainable)
      5. ln_post -> proj1 -> gelu                    (pretrained or random init, trainable)
      6. output_proj: 1280 -> 768                    (random init, trainable)
    """

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG):
        super().__init__()

        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        ds_top = cfg["downsampler"]
        ds_type = ds_top.get("type", "wf")
        ds_cfg = ds_top[ds_type]
        enc_cfg = cfg["encoder"]

        if ds_type == "stft":
            self.downsampler = DownSamplerSTFT(**ds_cfg)
        else:
            self.downsampler = DownSampler(**ds_cfg)

        self._ds_type = ds_type
        latent_dim = ds_cfg["latent_dim"]
        output_dim = enc_cfg["output_dim"]
        random_init = enc_cfg.get("random_init", False)
        n_layers = enc_cfg.get("n_layers", None)

        qwen_encoder = Qwen3OmniMoeAudioEncoder.from_pretrained(
            enc_cfg["qwen_pretrained_id"],
            attn_implementation=enc_cfg["attn_implementation"],
            dtype=torch.bfloat16,
        )
        d_model = qwen_encoder.config.d_model  # 1280

        self.input_proj = nn.Linear(latent_dim, d_model)

        self.positional_embedding = qwen_encoder.positional_embedding

        # Take first n_layers if specified, otherwise all 32
        if n_layers is not None:
            self.layers = nn.ModuleList(list(qwen_encoder.layers)[:n_layers])
        else:
            self.layers = qwen_encoder.layers

        self.ln_post = qwen_encoder.ln_post
        self.proj1 = qwen_encoder.proj1
        self.act = qwen_encoder.act

        self.output_proj = nn.Linear(d_model, output_dim)

        self.output_dim = output_dim
        self.max_source_positions = qwen_encoder.max_source_positions  # 1500
        self._attn_implementation = qwen_encoder.config._attn_implementation
        self._strides = ds_cfg["strides"]
        self._ds_hop_length = ds_cfg.get("hop_length", None)

        self.num_frozen_steps = enc_cfg.get("num_frozen_steps", 0)

        del qwen_encoder

        if random_init:
            self._reinit_qwen_modules(d_model)

        self.train()

    def freeze_layers(self):
        for p in self.layers.parameters():
            p.requires_grad = False

    def unfreeze_layers(self):
        for p in self.layers.parameters():
            p.requires_grad = True

    def _reinit_qwen_modules(self, d_model: int):
        """Re-initialize all Qwen-originated modules with random weights."""
        # Positional embedding: re-create from scratch (sinusoidal, deterministic)
        # — already non-learned sinusoidal, so just leave as-is.

        # Transformer layers
        for layer in self.layers:
            # Self-attention projections: Xavier uniform (good for attention)
            for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                proj = getattr(layer.self_attn, proj_name)
                nn.init.xavier_uniform_(proj.weight)
                if proj.bias is not None:
                    nn.init.zeros_(proj.bias)

            # FFN layers: Kaiming uniform (good for layers followed by nonlinearity)
            nn.init.kaiming_uniform_(layer.fc1.weight, a=math.sqrt(5))
            if layer.fc1.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.fc1.weight)
                nn.init.uniform_(layer.fc1.bias, -1 / math.sqrt(fan_in), 1 / math.sqrt(fan_in))

            nn.init.xavier_uniform_(layer.fc2.weight)
            if layer.fc2.bias is not None:
                nn.init.zeros_(layer.fc2.bias)

            # LayerNorms: reset to default (weight=1, bias=0)
            nn.init.ones_(layer.self_attn_layer_norm.weight)
            nn.init.zeros_(layer.self_attn_layer_norm.bias)
            nn.init.ones_(layer.final_layer_norm.weight)
            nn.init.zeros_(layer.final_layer_norm.bias)

        # Post-layer-norm
        nn.init.ones_(self.ln_post.weight)
        nn.init.zeros_(self.ln_post.bias)

        # proj1 (linear before activation): Kaiming
        nn.init.kaiming_uniform_(self.proj1.weight, a=math.sqrt(5))
        if self.proj1.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.proj1.weight)
            nn.init.uniform_(self.proj1.bias, -1 / math.sqrt(fan_in), 1 / math.sqrt(fan_in))

    def _prepare_attention_mask(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor):
        if self._attn_implementation == "flash_attention_2":
            return None

        seq_length = hidden_states.shape[0]
        attention_mask = torch.full(
            [1, 1, seq_length, seq_length],
            torch.finfo(hidden_states.dtype).min,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        for i in range(1, len(cu_seqlens)):
            attention_mask[..., cu_seqlens[i - 1]:cu_seqlens[i], cu_seqlens[i - 1]:cu_seqlens[i]] = 0
        return attention_mask

    def forward(self, waveform: torch.Tensor, wav_lens: torch.Tensor | None = None):
        """
        Args:
            waveform: [B, 2, T] binaural audio waveform at 48kHz.
            wav_lens: [B] actual waveform lengths per sample (in samples).
                      If None, all samples are assumed to have the same length T.

        Returns:
            hidden_states: [B, L_max, output_dim] padded encoder output.
            seq_lens: [B] actual sequence lengths after downsampling.
        """
        B, C, T = waveform.shape

        latent = self.downsampler(waveform)  # [B, 768, L_i]

        if wav_lens is not None:
            seq_lens = self._compute_seq_lens(wav_lens)
        else:
            seq_lens = torch.full((B,), latent.shape[2], dtype=torch.long, device=waveform.device)

        latent = latent.transpose(1, 2)  # [B, L_i, 768]

        hidden_states = self.input_proj(latent)  # [B, L_i, 1280]

        L_max = hidden_states.shape[1]
        pos_emb = self.positional_embedding.positional_embedding[:L_max, :].unsqueeze(0).to(hidden_states.dtype)
        hidden_states = hidden_states + pos_emb

        valid_tokens = []
        for i in range(B):
            valid_tokens.append(hidden_states[i, :seq_lens[i], :])
        hidden_states = torch.cat(valid_tokens, dim=0)  # [total_seq_len, 1280]

        cu_seqlens = torch.zeros(B + 1, dtype=torch.int32, device=hidden_states.device)
        cu_seqlens[1:] = seq_lens.cumsum(0).to(torch.int32)

        attention_mask = self._prepare_attention_mask(hidden_states, cu_seqlens)

        for encoder_layer in self.layers:
            layer_outputs = encoder_layer(
                hidden_states,
                cu_seqlens,
                attention_mask=attention_mask,
            )
            hidden_states = layer_outputs[0]

        hidden_states = self.ln_post(hidden_states)
        hidden_states = self.proj1(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.output_proj(hidden_states)  # [total_seq_len, output_dim]

        L_max_out = seq_lens.max().item()
        output = torch.zeros(B, L_max_out, self.output_dim, dtype=hidden_states.dtype, device=hidden_states.device)
        offset = 0
        for i in range(B):
            length = seq_lens[i].item()
            output[i, :length, :] = hidden_states[offset:offset + length, :]
            offset += length

        return output, seq_lens

    def _compute_seq_lens(self, wav_lens: torch.Tensor) -> torch.Tensor:
        """Compute output sequence lengths given input waveform lengths.

        For ``wf``:  traces through EncoderBlock stride chain
                     (kernel_size=2*stride, padding=ceil(stride/2)).
        For ``stft``: first applies the STFT hop, then the same stride formula.
        """
        L = wav_lens.clone()
        if self._ds_type == "stft":
            hop = self._ds_hop_length
            L = (L - hop).div(hop, rounding_mode="floor") + 1
        for s in self._strides:
            k = 2 * s
            p = math.ceil(s / 2)
            L = (L + 2 * p - k).div(s, rounding_mode="floor") + 1
        return L
