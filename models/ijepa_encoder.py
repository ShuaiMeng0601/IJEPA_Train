"""
I-JEPA audio encoder components for binaural pre-training.

IJEPAContextEncoder  — identical architecture to BinauralAudioEncoder, but the
                       Qwen transformer layers only process visible (unmasked)
                       tokens.  Masked positions are dropped from the packed
                       sequence before the Qwen layers, so the encoder never
                       "sees" them.

Predictor            — medium-depth bidirectional transformer.  It receives:
                         • context encoder output at visible positions
                         • a learnable mask_token + sinusoidal pos_emb at
                           masked positions
                       and returns predicted embeddings at masked positions,
                       which are aligned against the (EMA) target encoder's
                       output via a regression loss.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
)

from modules.downsampler import DownSampler
from modules.downsampler_stft import DownSamplerSTFT
from modules.downsampler_stft_v2 import DownSamplerSTFTV2

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "ijepa.yaml"


# ---------------------------------------------------------------------------
# Context encoder
# ---------------------------------------------------------------------------

class IJEPAContextEncoder(nn.Module):
    """
    Binaural audio context encoder for I-JEPA pre-training.

    Pipeline:
        [B, 2, T]
          → DownSampler            [B, latent_dim, L]
          → input_proj             [B, L, d_model]
          → + SinusoidsPositionEmb
          → drop masked positions  [sum(n_visible_i), d_model]   (packed)
          → 32 × Qwen layers
          → ln_post → proj1 → act
          → output_proj            [sum(n_visible_i), output_dim]
          → split back per sample  list[B] of [n_visible_i, output_dim]

    The submodule names are intentionally identical to BinauralAudioEncoder so
    that state-dict keys match and weights can be transferred directly.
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
        elif ds_type == "stft_v2":
            self.downsampler = DownSamplerSTFTV2(**ds_cfg)
        else:
            self.downsampler = DownSampler(**ds_cfg)

        self._ds_type = ds_type
        self._strides = ds_cfg["strides"]
        self._ds_hop_length = ds_cfg.get("hop_length", None)

        latent_dim = ds_cfg["latent_dim"]
        output_dim = enc_cfg["output_dim"]

        qwen_encoder = Qwen3OmniMoeAudioEncoder.from_pretrained(
            enc_cfg["qwen_pretrained_id"],
            attn_implementation=enc_cfg["attn_implementation"],
            dtype=torch.bfloat16,
        )
        d_model = qwen_encoder.config.d_model  # 1280

        self.input_proj = nn.Linear(latent_dim, d_model)
        self.positional_embedding = qwen_encoder.positional_embedding
        self.layers = qwen_encoder.layers
        self.ln_post = qwen_encoder.ln_post
        self.proj1 = qwen_encoder.proj1
        self.act = qwen_encoder.act
        self.output_proj = nn.Linear(d_model, output_dim)

        self.output_dim = output_dim
        self._attn_implementation = qwen_encoder.config._attn_implementation

        del qwen_encoder

    # ------------------------------------------------------------------
    # Internal helpers (same as BinauralAudioEncoder)
    # ------------------------------------------------------------------

    def _prepare_attention_mask(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor
    ) -> torch.Tensor | None:
        if self._attn_implementation == "flash_attention_2":
            return None
        seq_len = hidden_states.shape[0]
        mask = torch.full(
            [1, 1, seq_len, seq_len],
            torch.finfo(hidden_states.dtype).min, # negative infinity, causal attention
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        for i in range(1, len(cu_seqlens)):
            s, e = cu_seqlens[i - 1].item(), cu_seqlens[i].item()
            mask[..., s:e, s:e] = 0
        return mask

    def _compute_seq_lens(self, wav_lens: torch.Tensor) -> torch.Tensor:
        # calculate sequence lengths after downsampling and striding
        L = wav_lens.clone()
        if self._ds_type in ("stft", "stft_v2"):
            hop = self._ds_hop_length
            L = (L - hop).div(hop, rounding_mode="floor") + 1
        for s in self._strides:
            k, p = 2 * s, math.ceil(s / 2)
            L = (L + 2 * p - k).div(s, rounding_mode="floor") + 1
        return L

    # ------------------------------------------------------------------
    # Shared stem: downsampler → input_proj → positional embedding
    # Returns the full (unmasked) token sequence.
    # ------------------------------------------------------------------

    def _stem(
        self,
        waveform: torch.Tensor,
        wav_lens: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # turn the initial waveform into latent tokens with positional embedding
        # waveform -> downsampler -> latent tokens -> input_proj -> hidden states with positional embedding 
        """
        Args:
            waveform: [B, 2, T]    # B: batch size, 2: binaural, T: time steps
            wav_lens: [B] or None   # sequence lengths

        Returns:
            hidden:   [B, L_max, d_model]  (positional embedding already added)
            seq_lens: [B]
        """
        B = waveform.shape[0]
        latent = self.downsampler(waveform)  # [B, latent_dim, L]

        if wav_lens is not None:
            seq_lens = self._compute_seq_lens(wav_lens) 
        else:
            seq_lens = torch.full(
                (B,), latent.shape[2], dtype=torch.long, device=waveform.device
            )

        latent = latent.transpose(1, 2)       # [B, L, latent_dim]
        hidden = self.input_proj(latent)      # [B, L, d_model]

        L_max = hidden.shape[1]
        pos = (
            self.positional_embedding.positional_embedding[:L_max]
            .unsqueeze(0)
            .to(hidden.dtype)
        )
        hidden = hidden + pos                 # [B, L, d_model]
        return hidden, seq_lens

    # ------------------------------------------------------------------
    # Context encoder forward
    # ------------------------------------------------------------------

    def encode_visible(
        self,
        waveform: torch.Tensor,
        wav_lens: torch.Tensor | None,
        visible_indices: list[torch.Tensor],
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """
        Run the encoder on visible (unmasked) tokens only.

        Args:
            waveform:        [B, 2, T]
            wav_lens:        [B] actual waveform lengths, or None
            visible_indices: list[B] of sorted 1-D LongTensors

        Returns:
            ctx_embeds: list[B] of [n_visible_i, output_dim] tensors
            seq_lens:   [B] full (pre-masking) sequence lengths per sample
        """
        B = waveform.shape[0]
        hidden, seq_lens = self._stem(waveform, wav_lens)  # [B, L_max, d_model]

        # Gather visible tokens and pack into a flat variable-length sequence.
        visible_counts = torch.tensor(
            [vis.shape[0] for vis in visible_indices],
            dtype=torch.long,
            device=waveform.device,
        ) # [B], count how many tokens are visible in each sample
        packed = torch.cat(
            [hidden[i, visible_indices[i]] for i in range(B)], dim=0
        )  # [sum(n_visible_i), d_model] 
        # Example:
        # B=2
        # hidden: [2, 100, 768], visible_indices: [[0,2,4,...100], [1,3,5,...99]]
        # visible_counts: [50, 50]
        # packed: [100, 768] (cat of 50 tokens from sample 0 + 50 tokens from sample 1)

        cu_seqlens = torch.zeros(B + 1, dtype=torch.int32, device=waveform.device)
        cu_seqlens[1:] = visible_counts.cumsum(0).to(torch.int32)

        attn_mask = self._prepare_attention_mask(packed, cu_seqlens) 
        # make sure the attention is not cross samples, each sample is independent

        for layer in self.layers:
            packed = layer(packed, cu_seqlens, attention_mask=attn_mask)[0]

        packed = self.ln_post(packed)
        packed = self.proj1(packed)
        packed = self.act(packed)
        packed = self.output_proj(packed)  # [sum(n_visible_i), output_dim]

        # Split back into per-sample lists.
        ctx_embeds: list[torch.Tensor] = []
        offset = 0
        for i in range(B):
            n = visible_counts[i].item()
            ctx_embeds.append(packed[offset: offset + n])
            offset += n

        return ctx_embeds, seq_lens


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------

class _PredictorBlock(nn.Module):
    """Pre-norm bidirectional transformer block (SDPA, no causal mask)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop(a)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class Predictor(nn.Module):
    """
    Bidirectional transformer predictor for I-JEPA.

    Assembles a full-length sequence [B, L_max, dim]:
      • visible positions  ← context encoder output
      • masked positions   ← learnable mask_token + sinusoidal pos_emb

    After running all layers, returns predictions at masked positions only.
    These are regressed against the (stop-gradient) target encoder output.

    Args:
        dim:         embedding dimension (must match encoder output_dim)
        depth:       number of transformer layers
        num_heads:   attention heads
        mlp_ratio:   FFN hidden / dim ratio
        max_seq_len: upper bound on sequence length (for pos_emb precomputation)
        dropout:     dropout probability
    """

    def __init__(
        self,
        dim: int = 768,
        depth: int = 6,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        max_seq_len: int = 1500,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim

        self.mask_token = nn.Parameter(torch.zeros(dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        # Sinusoidal positional embedding (same formula as encoder)
        log_ts = np.log(10000.0) / (dim // 2 - 1)
        inv_ts = torch.exp(-log_ts * torch.arange(dim // 2).float())
        t = torch.arange(max_seq_len).float()
        scaled = t[:, None] * inv_ts[None, :]                      # [max_seq_len, dim//2]
        pos = torch.cat([scaled.sin(), scaled.cos()], dim=1)        # [max_seq_len, dim]
        self.register_buffer("pos_emb", pos, persistent=False)

        self.layers = nn.ModuleList(
            [_PredictorBlock(dim, num_heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        ctx_embeds: list[torch.Tensor],
        visible_indices: list[torch.Tensor],
        masked_indices: list[torch.Tensor],
        seq_lens: torch.Tensor,
    ) -> list[torch.Tensor]:
        """
        Args:
            ctx_embeds:      list[B] of [n_visible_i, dim]
            visible_indices: list[B] of [n_visible_i] LongTensors
            masked_indices:  list[B] of [n_masked_i]  LongTensors
            seq_lens:        [B] full sequence lengths

        Returns:
            pred_embeds: list[B] of [n_masked_i, dim]
        """
        B = len(ctx_embeds)
        L_max = seq_lens.max().item()
        device = ctx_embeds[0].device
        dtype = ctx_embeds[0].dtype

        # Build padded full-sequence tensor.
        x = torch.zeros(B, L_max, self.dim, device=device, dtype=dtype)
        # True = padding position (ignored by MHA), MHA dont attend to padding tokens
        pad_mask = torch.ones(B, L_max, dtype=torch.bool, device=device)

        for i in range(B):
            L_i = seq_lens[i].item()
            vis, msk = visible_indices[i], masked_indices[i]

            x[i, vis] = ctx_embeds[i].to(dtype)
            # mask_token is learnable parameters
            x[i, msk] = self.mask_token.to(dtype) + self.pos_emb[msk].to(dtype)
            pad_mask[i, :L_i] = False

        for layer in self.layers:
            x = layer(x, key_padding_mask=pad_mask)

        x = self.norm(x)

        return [x[i, masked_indices[i]] for i in range(B)]
