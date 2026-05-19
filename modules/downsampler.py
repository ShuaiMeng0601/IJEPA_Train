import torch
from torch import nn
from modules.autoencoders import EncoderBlock, WNConv1d, get_activation


class DownSampler(nn.Module):
    def __init__(self,
                 in_channels=2,
                 channels=128,
                 latent_dim=768,
                 c_mults=[1, 2, 4, 8, 16],
                 strides=[3, 4, 4, 4, 5],
                 use_snake=True):
        super().__init__()

        c_mults = [1] + c_mults
        self.depth = len(c_mults)

        layers = [
            WNConv1d(in_channels=in_channels, out_channels=c_mults[0] * channels, kernel_size=7, padding=3)
        ]

        for i in range(self.depth - 1):
            layers += [EncoderBlock(in_channels=c_mults[i] * channels, out_channels=c_mults[i + 1] * channels,
                                    stride=strides[i], use_snake=use_snake)]

        layers += [
            get_activation("snake" if use_snake else "elu",
                           channels=c_mults[-1] * channels),
            WNConv1d(in_channels=c_mults[-1] * channels, out_channels=latent_dim, kernel_size=3, padding=1)
        ]

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
