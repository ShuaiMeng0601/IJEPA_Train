"""Building blocks for the STFT-based SpectrogramConvNeXt downsampler.

Contains SnakeBeta activation, weight-normed convolutions, ConvNeXtBlock,
and helper utilities ported from the AVAE codebase.
"""

import math
from functools import partial
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch import amp
from torch.nn.utils import weight_norm


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------

@torch.jit.script
def fused_snake(x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    return x + (1.0 / (beta + 1e-9)) * torch.pow(torch.sin(x * alpha), 2)


class SnakeBeta(nn.Module):
    """Snake activation with separate alpha (frequency) and beta (magnitude)."""

    def __init__(self, in_features: int, alpha: float = 1.0,
                 alpha_trainable: bool = True, alpha_logscale: bool = True):
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale
        if alpha_logscale:
            self.alpha = nn.Parameter(torch.zeros(in_features) * alpha)
            self.beta = nn.Parameter(torch.zeros(in_features) * alpha)
        else:
            self.alpha = nn.Parameter(torch.ones(in_features) * alpha)
            self.beta = nn.Parameter(torch.ones(in_features) * alpha)
        self.alpha.requires_grad = alpha_trainable
        self.beta.requires_grad = alpha_trainable

    def forward(self, x: Tensor) -> Tensor:
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        beta = self.beta.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
            beta = torch.exp(beta)
        return fused_snake(x, alpha, beta)


# ---------------------------------------------------------------------------
# Convolutions
# ---------------------------------------------------------------------------

def WNConv1d(*args: Any, **kwargs: Any) -> nn.Conv1d:
    return weight_norm(nn.Conv1d(*args, **kwargs))


# ---------------------------------------------------------------------------
# LayerNorm (supports optional bias, operates in fp32)
# ---------------------------------------------------------------------------

class LayerNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-5, use_bias: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.bias = nn.Parameter(torch.zeros(size)) if use_bias else None
        self.eps = eps

    def forward(self, tensor: Tensor) -> Tensor:
        dtype = tensor.dtype
        with amp.autocast("cuda", enabled=True, dtype=torch.float32):
            tensor = F.layer_norm(tensor, self.weight.shape, self.weight, self.bias, self.eps)
        return tensor.to(dtype)



# ---------------------------------------------------------------------------
# ConvNeXtBlock
# ---------------------------------------------------------------------------

class ConvNeXtBlock(nn.Module):
    """1-D ConvNeXt block with optional Snake activation (non-causal)."""

    def __init__(self, dim: int, intermediate_dim: int, use_snake: bool = False):
        super().__init__()
        self.dwconv = nn.Sequential(
            nn.ConstantPad1d((3, 3), 0),
            nn.Conv1d(dim, dim, kernel_size=7, groups=dim),
        )
        self.norm = LayerNorm(dim)
        self.pwconv1 = nn.Conv1d(dim, intermediate_dim, 1)
        self.act = SnakeBeta(intermediate_dim) if use_snake else nn.GELU()
        self.pwconv2 = nn.Conv1d(intermediate_dim, dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.dwconv(x)
        x = self.norm(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return residual + x


# ---------------------------------------------------------------------------
# Spectrogram encoder
# ---------------------------------------------------------------------------

class SpectrogramConvNeXtEncoder(nn.Module):
    """STFT-based encoder: waveform → spectrogram → ConvNeXt → latent.

    Non-causal only.  Temporal compression = enc_hop_length × prod(strides).

    Output shape: ``[B, latent_dim, T_out]``.
    """

    def __init__(
        self,
        channels: int = 192,
        latent_dim: int = 768,
        c_mults: list[int] = [1, 2, 4],
        strides: list[int] = [4, 4, 4],
        num_blocks: int = 2,
        n_fft: int = 64,
        hop_length: int = 15,
        use_snake: bool = True,
    ):
        super().__init__()
        assert len(c_mults) == len(strides)

        self.n_fft = n_fft
        self.hop_length = hop_length
        self.spectrogram_fn = partial(
            self._stft, n_fft=n_fft, hop_length=hop_length,
            win_length=n_fft, window_fn=torch.hann_window,
        )

        freq_bins = n_fft // 2 + 1
        # 2 mag channels + sin(phase_diff) + cos(phase_diff) = 4 × freq_bins
        spec_channels = 4 * freq_bins

        layers: list[nn.Module] = []
        layers.append(WNConv1d(spec_channels, c_mults[0] * channels, kernel_size=1, bias=False))

        for i in range(len(c_mults)):
            dim_in = c_mults[i] * channels
            dim_out = c_mults[i + 1] * channels if i < len(c_mults) - 1 else c_mults[-1] * channels
            for _ in range(num_blocks):
                layers.append(ConvNeXtBlock(dim_in, dim_in * 4, use_snake))
            layers.append(WNConv1d(dim_in, dim_out, kernel_size=2 * strides[i],
                                   stride=strides[i], padding=math.ceil(strides[i] / 2),
                                   padding_mode="zeros"))

        layers.append(WNConv1d(c_mults[-1] * channels, latent_dim, kernel_size=1, bias=False))
        self.layers = nn.Sequential(*layers)

    @staticmethod
    def _stft(wav: Tensor, n_fft: int, hop_length: int, win_length: int,
              window_fn: Callable[[int], Tensor]) -> Tensor:
        pad_l = (n_fft - hop_length) // 2
        pad_r = (n_fft - hop_length) - pad_l
        with torch.autocast(device_type=wav.device.type, enabled=False):
            wav = F.pad(wav, (pad_l, pad_r)).float()
            spec = torch.stft(wav, n_fft, hop_length=hop_length, win_length=win_length,
                              window=window_fn(win_length).to(wav), center=False,
                              normalized=False, onesided=True, return_complex=True)
        return spec

    def forward(self, x: Tensor) -> Tensor:
        """``x``: ``[B, 2, T]`` → ``[B, latent_dim, T_out]``."""
        B, C, T = x.shape
        x = x.reshape(B * C, T)

        with torch.autocast(device_type=x.device.type, enabled=False):
            spec = self.spectrogram_fn(x.float())          # [B*2, freq, frames] complex
            spec = spec.reshape(B, C, *spec.shape[1:])     # [B, 2, freq, frames]
            mag = spec.abs()                                # [B, 2, freq, frames]
            phase = spec.angle()                            # [B, 2, freq, frames]
            phase_diff = phase[:, 0] - phase[:, 1]         # [B, freq, frames]
            spectrogram = torch.cat([
                mag[:, 0], mag[:, 1],
                torch.sin(phase_diff),
                torch.cos(phase_diff),
            ], dim=1)                                       # [B, 4*freq, frames]

        return self.layers(spectrogram.to(x.dtype))
