from __future__ import annotations

import math
import random
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import (
    PairedSpeckleDataset,
    SelfSupervisedSpeckleDataset,
    collate_paired_samples,
    collate_self_supervised_samples,
)
from data.utils import ensure_dir
from model.baseline_cnn import BaselineCNN
from model.baseline_gaussian import BaselineGaussian
from model.baseline_identity import BaselineIdentity
from model.baseline_resnet import BaselineResNet
from model.baseline_unet import BaselineUNet
from model.baseline_unet_legacy import BaselineLegacyUNet
from model.ours import ResidualUNet


def set_full_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(model_name: str) -> torch.nn.Module:
    name = model_name.lower()
    if name == "baseline_identity":
        return BaselineIdentity()
    if name == "baseline_gaussian":
        return BaselineGaussian()
    if name == "baseline_cnn":
        return BaselineCNN()
    if name == "baseline_resnet":
        return BaselineResNet()
    if name == "baseline_unet":
        return BaselineUNet()
    if name == "baseline_unet_legacy":
        return BaselineLegacyUNet()
    if name == "ours":
        return ResidualUNet()
    raise ValueError(f"Unsupported model '{model_name}'.")


def build_dataloader(
    split_file: str,
    split: str,
    batch_size: int,
    shuffle: bool,
    image_size: int | tuple[int, int] | None = None,
    size_divisor: int = 4,
    augment: bool = False,
    patch_size: int | tuple[int, int] | None = None,
    random_patch: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    dataset = PairedSpeckleDataset(
        split_file=split_file,
        split=split,
        image_size=image_size,
        augment=augment,
        patch_size=patch_size,
        random_patch=random_patch,
    )
    collate_fn = partial(collate_paired_samples, size_divisor=size_divisor)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        persistent_workers=num_workers > 0,
    )


def build_ssl_dataloader(
    split_file: str,
    split: str,
    batch_size: int,
    shuffle: bool,
    sources: tuple[str, ...],
    image_size: int | tuple[int, int] | None = None,
    size_divisor: int = 16,
    augment: bool = False,
    patch_size: int | tuple[int, int] | None = None,
    random_patch: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    dataset = SelfSupervisedSpeckleDataset(
        split_file=split_file,
        split=split,
        image_size=image_size,
        sources=sources,
        augment=augment,
        patch_size=patch_size,
        random_patch=random_patch,
    )
    collate_fn = partial(collate_self_supervised_samples, size_divisor=size_divisor)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        persistent_workers=num_workers > 0,
    )


def crop_to_size(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    height, width = size
    return image[..., :height, :width]


def masked_mse_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    squared_error = (prediction - target) ** 2
    weighted_error = squared_error * mask
    return weighted_error.sum() / mask.sum().clamp_min(1.0)


def compute_psnr(prediction: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((prediction - target) ** 2).item()
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def compute_ssim(prediction: torch.Tensor, target: torch.Tensor) -> float:
    pred = prediction.detach().float().unsqueeze(0)
    tgt = target.detach().float().unsqueeze(0)

    _, channels, height, width = pred.shape
    kernel_size = min(11, height, width)
    if kernel_size % 2 == 0:
        kernel_size = max(kernel_size - 1, 1)
    if kernel_size <= 1:
        return 1.0 if torch.allclose(pred, tgt) else 0.0

    sigma = 1.5 if kernel_size >= 11 else max(kernel_size / 6.0, 1e-6)
    coords = torch.arange(kernel_size, dtype=pred.dtype, device=pred.device) - (kernel_size - 1) / 2.0
    gauss = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    gauss = gauss / gauss.sum()
    kernel_2d = torch.outer(gauss, gauss)
    kernel = kernel_2d.expand(channels, 1, kernel_size, kernel_size).contiguous()

    padding = kernel_size // 2
    mu_x = F.conv2d(pred, kernel, padding=padding, groups=channels)
    mu_y = F.conv2d(tgt, kernel, padding=padding, groups=channels)

    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv2d(pred * pred, kernel, padding=padding, groups=channels) - mu_x_sq
    sigma_y_sq = F.conv2d(tgt * tgt, kernel, padding=padding, groups=channels) - mu_y_sq
    sigma_xy = F.conv2d(pred * tgt, kernel, padding=padding, groups=channels) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = numerator / denominator.clamp_min(1e-12)
    return float(ssim_map.mean().item())


def compute_pcc(prediction: torch.Tensor, target: torch.Tensor) -> float:
    pred = prediction.detach().float().reshape(-1)
    tgt = target.detach().float().reshape(-1)

    pred_centered = pred - pred.mean()
    tgt_centered = tgt - tgt.mean()

    numerator = torch.sum(pred_centered * tgt_centered).item()
    denominator = (
        torch.sqrt(torch.sum(pred_centered ** 2)) * torch.sqrt(torch.sum(tgt_centered ** 2))
    ).item()
    return numerator / denominator if denominator > 1e-12 else 0.0


def default_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if requested == "mps":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if requested == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def save_checkpoint(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    torch.save(payload, path)
