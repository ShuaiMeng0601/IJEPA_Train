"""STFT-based downsampler using SpectrogramConvNeXt architecture.

Drop-in replacement for ``DownSampler`` (waveform convolution).  Input/output
contract is identical: ``[B, in_channels, T] → [B, latent_dim, L]``.
"""

import math

from modules.stft_components import SpectrogramConvNeXtEncoder


class DownSamplerSTFT(SpectrogramConvNeXtEncoder):
    """Thin wrapper that re-exports :class:`SpectrogramConvNeXtEncoder`
    with the same ``__init__`` signature as ``DownSampler`` (keyword args
    from YAML config).
    """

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
        strides = kwargs.get("strides", [4, 4, 4])
        super().__init__(**kwargs)
        self.strides = strides
