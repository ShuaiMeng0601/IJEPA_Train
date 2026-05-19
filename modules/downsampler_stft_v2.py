"""STFT-based downsampler V2 — deeper ConvNeXt with AVAE-inspired config.

Same interface as ``DownSamplerSTFT``: ``[B, in_channels, T] → [B, latent_dim, L]``.

Key differences from V1:
  - hop_length 16 (vs 15)
  - strides [3, 4, 5] (vs [4, 4, 4])
  - 4 ConvNeXt blocks per stage = 12 total (vs 2 per stage = 6 total)
"""

import math

from modules.stft_components import SpectrogramConvNeXtEncoder


class DownSamplerSTFTV2(SpectrogramConvNeXtEncoder):
    """V2 STFT downsampler with deeper ConvNeXt encoder."""

    def compute_output_length(self, input_length: int) -> int:
        """Return the temporal length *L* given a waveform length *T*.

        Steps:
          1. STFT: ``L_spec = floor((T - hop) / hop) + 1``
          2. Each strided conv (k=2s, p=ceil(s/2)):
             ``L = floor((L + 2p - k) / s) + 1``
        """
        L = (input_length - self.hop_length) // self.hop_length + 1
        for s in self.strides:
            k = 2 * s
            p = math.ceil(s / 2)
            L = (L + 2 * p - k) // s + 1
        return L

    def __init__(self, **kwargs):
        strides = kwargs.get("strides", [3, 4, 5])
        super().__init__(**kwargs)
        self.strides = strides
