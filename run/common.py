from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import PairedSpeckleDataset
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
    image_size: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = PairedSpeckleDataset(split_file=split_file, split=split, image_size=image_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def compute_psnr(prediction: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((prediction - target) ** 2).item()
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def compute_ssim(prediction: torch.Tensor, target: torch.Tensor) -> float:
    pred = prediction.detach().float()
    tgt = target.detach().float()
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    mu_x = pred.mean().item()
    mu_y = tgt.mean().item()
    sigma_x = pred.var(unbiased=False).item()
    sigma_y = tgt.var(unbiased=False).item()
    sigma_xy = ((pred - mu_x) * (tgt - mu_y)).mean().item()

    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
    return numerator / denominator if denominator != 0 else 1.0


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
