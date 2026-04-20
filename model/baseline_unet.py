from __future__ import annotations

import torch
import torch.nn as nn


def match_spatial_size(source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    diff_y = reference.size(2) - source.size(2)
    diff_x = reference.size(3) - source.size(3)

    if diff_y > 0 or diff_x > 0:
        source = torch.nn.functional.pad(
            source,
            (max(diff_x // 2, 0), max(diff_x - diff_x // 2, 0), max(diff_y // 2, 0), max(diff_y - diff_y // 2, 0)),
        )

    if diff_y < 0 or diff_x < 0:
        crop_top = max((-diff_y) // 2, 0)
        crop_left = max((-diff_x) // 2, 0)
        crop_bottom = crop_top + reference.size(2)
        crop_right = crop_left + reference.size(3)
        source = source[:, :, crop_top:crop_bottom, crop_left:crop_right]

    return source


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineUNet(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(base_channels * 2, base_channels * 4)

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_channels * 2, base_channels)

        self.head = nn.Sequential(
            nn.Conv2d(base_channels, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool1(enc1))
        bottleneck = self.bottleneck(self.pool2(enc2))

        dec2 = self.up2(bottleneck)
        dec2 = match_spatial_size(dec2, enc2)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.dec2(dec2)

        dec1 = self.up1(dec2)
        dec1 = match_spatial_size(dec1, enc1)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.dec1(dec1)

        output = self.head(dec1)
        return match_spatial_size(output, x)
