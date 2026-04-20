from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "raw_data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SPLITS_DIR = ARTIFACTS_DIR / "splits"


def set_seed(seed: int) -> None:
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def image_id_from_name(name: str) -> str:
    stem = Path(name).stem
    return stem.split("_")[-1]


def build_pairs(
    input_dir: Path | None = None,
    target_dir: Path | None = None,
) -> list[dict[str, str]]:
    input_dir = input_dir or (RAW_DATA_DIR / "diffr")
    target_dir = target_dir or (RAW_DATA_DIR / "direc")

    input_map = {image_id_from_name(path.name): path for path in sorted(input_dir.glob("*.tiff"))}
    target_map = {image_id_from_name(path.name): path for path in sorted(target_dir.glob("*.tiff"))}

    missing_in_target = sorted(set(input_map) - set(target_map))
    missing_in_input = sorted(set(target_map) - set(input_map))
    if missing_in_target or missing_in_input:
        raise ValueError(
            "Unmatched TIFF pairs found. "
            f"Missing target ids: {missing_in_target[:5]}, missing input ids: {missing_in_input[:5]}"
        )

    pairs: list[dict[str, str]] = []
    for sample_id in sorted(input_map):
        pairs.append(
            {
                "id": sample_id,
                "input_path": str(input_map[sample_id].resolve()),
                "target_path": str(target_map[sample_id].resolve()),
            }
        )
    return pairs


def make_split_manifest(
    pairs: list[dict[str, str]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1.")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1.")
    test_ratio = 1.0 - train_ratio - val_ratio
    if test_ratio <= 0:
        raise ValueError("train_ratio + val_ratio must be less than 1.")

    shuffled = list(pairs)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    total = len(shuffled)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    manifest = {
        "seed": seed,
        "counts": {
            "train": train_end,
            "val": val_end - train_end,
            "test": total - val_end,
        },
        "splits": {
            "train": shuffled[:train_end],
            "val": shuffled[train_end:val_end],
            "test": shuffled[val_end:],
        },
    }
    return manifest


def load_grayscale_image(
    path: str | Path,
    image_size: int | tuple[int, int] | None = None,
) -> np.ndarray:
    from PIL import Image

    img = Image.open(path).convert("F")
    if image_size is not None:
        if isinstance(image_size, int):
            resize_size = (image_size, image_size)
        else:
            resize_size = image_size
        img = img.resize(resize_size, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)

    min_value = float(arr.min())
    max_value = float(arr.max())
    if max_value > min_value:
        arr = (arr - min_value) / (max_value - min_value)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    return arr


def align_size(value: int, size_divisor: int) -> int:
    if size_divisor <= 1:
        return value
    return ((value + size_divisor - 1) // size_divisor) * size_divisor


def pad_image_tensor(image: torch.Tensor, target_height: int, target_width: int) -> torch.Tensor:
    pad_height = target_height - image.size(-2)
    pad_width = target_width - image.size(-1)
    if pad_height < 0 or pad_width < 0:
        raise ValueError("target size must be greater than or equal to image size.")
    if pad_height == 0 and pad_width == 0:
        return image
    return F.pad(image, (0, pad_width, 0, pad_height))
