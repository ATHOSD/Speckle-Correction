from __future__ import annotations

import torch
import torch.nn as nn


class BaselineIdentity(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x
