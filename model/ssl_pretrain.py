from __future__ import annotations

import torch
import torch.nn as nn

from model.ours import ResidualConvBlock, match_spatial_size


class SpeckleEncoder(nn.Module):
    def __init__(self, in_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        self.enc1 = ResidualConvBlock(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResidualConvBlock(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = ResidualConvBlock(base_channels * 2, base_channels * 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool1(enc1))
        bottleneck = self.bottleneck(self.pool2(enc2))
        return enc1, enc2, bottleneck


class MaskedReconstructionDecoder(nn.Module):
    def __init__(self, out_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        # Use a lightweight decoder without U-Net skip concatenations so the
        # encoder must preserve more global context during masked pretraining.
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = ResidualConvBlock(base_channels * 2, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ResidualConvBlock(base_channels, base_channels)
        self.head = nn.Sequential(
            nn.Conv2d(base_channels, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, enc1: torch.Tensor, enc2: torch.Tensor, bottleneck: torch.Tensor) -> torch.Tensor:
        dec2 = self.up2(bottleneck)
        dec2 = match_spatial_size(dec2, enc2)
        dec2 = self.dec2(dec2)

        dec1 = self.up1(dec2)
        dec1 = match_spatial_size(dec1, enc1)
        dec1 = self.dec1(dec1)
        output = self.head(dec1)
        return match_spatial_size(output, enc1)


class MaskedAutoencoderUNet(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        self.encoder = SpeckleEncoder(in_channels=in_channels, base_channels=base_channels)
        self.decoder = MaskedReconstructionDecoder(out_channels=out_channels, base_channels=base_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc1, enc2, bottleneck = self.encoder(x)
        return self.decoder(enc1, enc2, bottleneck)
