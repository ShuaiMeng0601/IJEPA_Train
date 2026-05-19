from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import yaml
from transformers import AutoTokenizer

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "config.yaml"


class SinusoidsPositionEmbedding(nn.Module):
    """Fixed sinusoidal positional embedding (same formulation as the encoder's)."""

    def __init__(self, length, channels, max_timescale=10000):
        super().__init__()
        if channels % 2 != 0:
            raise ValueError("SinusoidsPositionEmbedding requires even channels")
        log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(
            -log_timescale_increment * torch.arange(channels // 2).float()
        )
        scaled_time = torch.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
        self.register_buffer(
            "positional_embedding",
            torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1),
            persistent=False,
        )

    def forward(self, seqlen: int):
        return self.positional_embedding[:seqlen, :]


class RotaryPositionEmbedding(nn.Module):
    """Standard 1-D Rotary Position Embedding with precomputed cos/sin cache."""

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, max_seq_len: int):
        t = torch.arange(max_seq_len, device=self.inv_freq.device).float()
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def apply(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply 1-D RoPE to query and key tensors.

        Args:
            q, k: [B, nhead, S, head_dim]
            seq_len: current sequence length (selects the first ``seq_len``
                     entries from the precomputed cos/sin cache).
        """
        cos = self.cos_cached[:seq_len][None, None, :, :]
        sin = self.sin_cached[:seq_len][None, None, :, :]
        q_rot = (q * cos) + (self._rotate_half(q) * sin)
        k_rot = (k * cos) + (self._rotate_half(k) * sin)
        return q_rot, k_rot


class CaptionDecoderLayer(nn.Module):
    """Pre-norm transformer decoder layer with 1-D RoPE in self-attention."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = dropout

        self.q_proj_sa = nn.Linear(d_model, d_model)
        self.k_proj_sa = nn.Linear(d_model, d_model)
        self.v_proj_sa = nn.Linear(d_model, d_model)
        self.out_proj_sa = nn.Linear(d_model, d_model)

        self.q_proj_ca = nn.Linear(d_model, d_model)
        self.k_proj_ca = nn.Linear(d_model, d_model)
        self.v_proj_ca = nn.Linear(d_model, d_model)
        self.out_proj_ca = nn.Linear(d_model, d_model)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm_sa = nn.LayerNorm(d_model)
        self.norm_ca = nn.LayerNorm(d_model)
        self.norm_ffn = nn.LayerNorm(d_model)

        self.drop_resid = nn.Dropout(dropout)
        self.drop_ffn = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        rope: RotaryPositionEmbedding,
        self_attn_mask: torch.Tensor | None = None,
        cross_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, S, D = x.shape
        L = memory.shape[1]

        # ---- self-attention (with RoPE) ----
        residual = x
        h = self.norm_sa(x)
        q = self.q_proj_sa(h).view(B, S, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj_sa(h).view(B, S, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj_sa(h).view(B, S, self.nhead, self.head_dim).transpose(1, 2)
        q, k = rope.apply(q, k, S)
        sa = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=self_attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        sa = sa.transpose(1, 2).contiguous().view(B, S, D)
        x = residual + self.drop_resid(self.out_proj_sa(sa))

        # ---- cross-attention (no RoPE) ----
        residual = x
        h = self.norm_ca(x)
        q = self.q_proj_ca(h).view(B, S, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj_ca(memory).view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj_ca(memory).view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        ca = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=cross_attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        ca = ca.transpose(1, 2).contiguous().view(B, S, D)
        x = residual + self.drop_resid(self.out_proj_ca(ca))

        # ---- feed-forward ----
        residual = x
        h = self.norm_ffn(x)
        x = residual + self.drop_resid(self.linear2(self.drop_ffn(F.gelu(self.linear1(h)))))

        return x


class SpatialCaptionDecoder(nn.Module):
    """Transformer decoder that cross-attends to binaural encoder latents and
    autoregressively produces spatial audio captions.

    Encoder output ``[B, L, d_model]`` is enriched with a fixed sinusoidal
    positional embedding before being used as cross-attention memory.  Text
    token self-attention uses 1-D RoPE.
    """

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG):
        super().__init__()

        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        dec_cfg = cfg["decoder"]
        encoder_output_dim: int = cfg["encoder"]["output_dim"]

        tokenizer_path: str = dec_cfg["tokenizer_id"]
        d_model: int = dec_cfg["d_model"]
        nhead: int = dec_cfg["nhead"]
        num_layers: int = dec_cfg["num_layers"]
        dim_feedforward: int = dec_cfg["dim_feedforward"]
        max_seq_len: int = dec_cfg["max_seq_len"]
        max_source_len: int = dec_cfg["max_source_len"]
        dropout: float = dec_cfg["dropout"]

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        base_vocab_size = len(self.tokenizer)
        self.bos_token_id = base_vocab_size
        full_vocab_size = base_vocab_size + 1

        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.max_seq_len = max_seq_len

        # Project encoder output to decoder d_model if dimensions differ
        if encoder_output_dim != d_model:
            self.memory_proj = nn.Linear(encoder_output_dim, d_model)
        else:
            self.memory_proj = nn.Identity()

        self.token_embedding = nn.Embedding(full_vocab_size, d_model)
        nn.init.xavier_uniform_(self.token_embedding.weight)

        self.memory_pos_emb = SinusoidsPositionEmbedding(max_source_len, d_model)
        self.rope = RotaryPositionEmbedding(self.head_dim, max_seq_len)

        self.layers = nn.ModuleList(
            [CaptionDecoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.output_proj = nn.Linear(d_model, full_vocab_size, bias=False)
        self.output_proj.weight = self.token_embedding.weight

        self.pad_token_id = self.tokenizer.pad_token_id
        self.eos_token_id = self.tokenizer.eos_token_id

    # ------------------------------------------------------------------
    # Mask builders
    # ------------------------------------------------------------------

    def _build_self_attn_mask(
        self,
        S: int,
        tgt_padding_mask: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Causal + target-padding mask  ->  ``[B, 1, S, S]`` float mask."""
        causal = torch.triu(
            torch.full((S, S), float("-inf"), device=device, dtype=dtype),
            diagonal=1,
        )[None, None, :, :]

        if tgt_padding_mask is None:
            return causal

        pad = torch.where(
            tgt_padding_mask[:, None, None, :],
            torch.tensor(float("-inf"), device=device, dtype=dtype),
            torch.tensor(0.0, device=device, dtype=dtype),
        )
        return causal + pad

    def _build_cross_attn_mask(
        self,
        mem_padding_mask: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Memory-padding mask  ->  ``[B, 1, 1, L]`` float mask."""
        if mem_padding_mask is None:
            return None
        return torch.where(
            mem_padding_mask[:, None, None, :],
            torch.tensor(float("-inf"), device=device, dtype=dtype),
            torch.tensor(0.0, device=device, dtype=dtype),
        )

    # ------------------------------------------------------------------
    # Forward (teacher-forced training)
    # ------------------------------------------------------------------

    def forward(
        self,
        encoder_out: torch.Tensor,
        encoder_seq_lens: torch.Tensor,
        token_ids: torch.Tensor,
        token_lens: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            encoder_out:      ``[B, L, d_model]`` padded encoder output.
            encoder_seq_lens: ``[B]`` valid encoder lengths.
            token_ids:        ``[B, S]`` target text token ids.
            token_lens:       ``[B]`` valid token lengths (excl. padding).

        Returns:
            logits: ``[B, S, vocab_size]``
        """
        B, S = token_ids.shape
        L = encoder_out.shape[1]
        device = token_ids.device
        dtype = encoder_out.dtype

        memory = self.memory_proj(encoder_out) + self.memory_pos_emb(L).unsqueeze(0).to(dtype)

        x = self.token_embedding(token_ids).to(dtype)

        mem_pad = torch.arange(L, device=device)[None, :] >= encoder_seq_lens[:, None]
        tgt_pad = torch.arange(S, device=device)[None, :] >= token_lens[:, None]

        sa_mask = self._build_self_attn_mask(S, tgt_pad, device, dtype)
        ca_mask = self._build_cross_attn_mask(mem_pad, device, dtype)

        for layer in self.layers:
            x = layer(x, memory, self.rope, sa_mask, ca_mask)

        return self.output_proj(self.final_norm(x))

    # ------------------------------------------------------------------
    # Autoregressive generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        encoder_out: torch.Tensor,
        encoder_seq_lens: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        """Greedy / sampling generation.

        Args:
            encoder_out:      ``[B, L, d_model]``
            encoder_seq_lens: ``[B]``
            max_new_tokens:   maximum tokens to generate.
            temperature:      softmax temperature (0 → greedy).
            top_k:            top-k filtering (0 → disabled).
            top_p:            nucleus sampling threshold (1.0 → disabled).

        Returns:
            token_ids: ``[B, S_gen]`` including the leading BOS token.
        """
        B, L = encoder_out.shape[:2]
        device = encoder_out.device
        dtype = encoder_out.dtype

        memory = self.memory_proj(encoder_out) + self.memory_pos_emb(L).unsqueeze(0).to(dtype)

        mem_pad = torch.arange(L, device=device)[None, :] >= encoder_seq_lens[:, None]
        ca_mask = self._build_cross_attn_mask(mem_pad, device, dtype)

        generated = torch.full((B, 1), self.bos_token_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            S = generated.shape[1]
            x = self.token_embedding(generated).to(dtype)

            sa_mask = self._build_self_attn_mask(S, None, device, dtype)

            for layer in self.layers:
                x = layer(x, memory, self.rope, sa_mask, ca_mask)

            logits = self.output_proj(self.final_norm(x))[:, -1, :]

            next_token = self._sample(logits, temperature, top_k, top_p)

            next_token[finished] = self.pad_token_id
            generated = torch.cat([generated, next_token], dim=1)

            finished = finished | (next_token.squeeze(-1) == self.eos_token_id)
            if finished.all():
                break

        return generated

    @staticmethod
    def _sample(
        logits: torch.Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor:
        if temperature == 0.0:
            return logits.argmax(dim=-1, keepdim=True)

        logits = logits / temperature

        if top_k > 0:
            topk_vals = torch.topk(logits, top_k, dim=-1).values
            logits[logits < topk_vals[:, -1:]] = float("-inf")

        if top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            remove = (cum_probs - F.softmax(sorted_logits, dim=-1)) >= top_p
            sorted_logits[remove] = float("-inf")
            logits = logits.scatter(-1, sorted_idx, sorted_logits)

        return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def decode_tokens(self, token_ids: torch.Tensor) -> list[str]:
        """Decode token id tensor to a list of strings."""
        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(0)
        special = {self.bos_token_id, self.pad_token_id, self.eos_token_id}
        return [
            self.tokenizer.decode(
                [t for t in ids.tolist() if t not in special],
                skip_special_tokens=True,
            )
            for ids in token_ids
        ]
