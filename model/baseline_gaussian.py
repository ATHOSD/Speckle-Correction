from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineGaussian(nn.Module):
    def __init__(self, kernel_size: int = 5, sigma: float = 1.0) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd.")
        self.kernel_size = kernel_size
        self.sigma = sigma
        kernel = self._build_kernel(kernel_size, sigma)
        self.register_buffer("kernel", kernel)

    @staticmethod
    def _build_kernel(kernel_size: int, sigma: float) -> torch.Tensor:
        radius = kernel_size // 2
        coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()
        return kernel.view(1, 1, kernel_size, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padding = self.kernel_size // 2
        out = F.conv2d(x, self.kernel, padding=padding)
        return out.clamp(0.0, 1.0)
