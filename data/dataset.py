from __future__ import annotations

import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from data.utils import align_size, load_grayscale_image, pad_image_tensor, read_json


class PairedSpeckleDataset(Dataset):
    def __init__(
        self,
        split_file: str | Path,
        split: str,
        image_size: int | tuple[int, int] | None = None,
        augment: bool = False,
        patch_size: int | tuple[int, int] | None = None,
        random_patch: bool = False,
    ) -> None:
        payload = read_json(Path(split_file))
        if split not in payload["splits"]:
            raise ValueError(f"Unknown split '{split}'.")

        self.records = payload["splits"][split]
        self.split = split
        self.image_size = image_size
        self.augment = augment
        self.patch_size = patch_size
        self.random_patch = random_patch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        record = self.records[index]
        input_image = load_grayscale_image(record["input_path"], image_size=self.image_size)
        target_image = load_grayscale_image(record["target_path"], image_size=self.image_size)
        input_tensor = torch.from_numpy(input_image).unsqueeze(0)
        target_tensor = torch.from_numpy(target_image).unsqueeze(0)

        if self.patch_size is not None:
            input_tensor, target_tensor = apply_paired_patch_crop(
                input_tensor,
                target_tensor,
                patch_size=self.patch_size,
                random_crop=self.random_patch,
            )

        if self.augment:
            input_tensor, target_tensor = apply_paired_augmentation(input_tensor, target_tensor)

        height, width = input_tensor.shape[-2:]

        return {
            "id": record["id"],
            "input_path": record["input_path"],
            "target_path": record["target_path"],
            "input": input_tensor,
            "target": target_tensor,
            "original_size": (height, width),
        }


class SelfSupervisedSpeckleDataset(Dataset):
    def __init__(
        self,
        split_file: str | Path,
        split: str,
        image_size: int | tuple[int, int] | None = None,
        sources: tuple[str, ...] = ("input",),
        augment: bool = False,
        patch_size: int | tuple[int, int] | None = None,
        random_patch: bool = False,
    ) -> None:
        payload = read_json(Path(split_file))
        if split not in payload["splits"]:
            raise ValueError(f"Unknown split '{split}'.")
        if not sources:
            raise ValueError("sources must contain at least one of 'input' or 'target'.")
        allowed_sources = {"input", "target"}
        if any(source not in allowed_sources for source in sources):
            raise ValueError("sources must only contain 'input' and/or 'target'.")

        self.records = payload["splits"][split]
        self.image_size = image_size
        self.augment = augment
        self.patch_size = patch_size
        self.random_patch = random_patch
        self.samples: list[dict[str, str]] = []
        for record in self.records:
            if "input" in sources:
                self.samples.append({"id": f"{record['id']}_input", "image_path": record["input_path"]})
            if "target" in sources:
                self.samples.append({"id": f"{record['id']}_target", "image_path": record["target_path"]})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        sample = self.samples[index]
        image = load_grayscale_image(sample["image_path"], image_size=self.image_size)
        image_tensor = torch.from_numpy(image).unsqueeze(0)
        if self.patch_size is not None:
            image_tensor = apply_single_image_patch_crop(
                image_tensor,
                patch_size=self.patch_size,
                random_crop=self.random_patch,
            )
        if self.augment:
            image_tensor = apply_single_image_augmentation(image_tensor)
        return {
            "id": sample["id"],
            "image_path": sample["image_path"],
            "image": image_tensor,
            "original_size": tuple(image_tensor.shape[-2:]),
        }


def normalize_patch_size(patch_size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(patch_size, int):
        return patch_size, patch_size
    return patch_size


def choose_crop_start(length: int, crop_length: int, random_crop: bool) -> int:
    if length <= crop_length:
        return 0
    if random_crop:
        return random.randint(0, length - crop_length)
    return (length - crop_length) // 2


def crop_tensor(image: torch.Tensor, patch_size: int | tuple[int, int], random_crop: bool) -> torch.Tensor:
    patch_height, patch_width = normalize_patch_size(patch_size)
    height, width = image.shape[-2:]
    crop_height = min(height, patch_height)
    crop_width = min(width, patch_width)
    top = choose_crop_start(height, crop_height, random_crop=random_crop)
    left = choose_crop_start(width, crop_width, random_crop=random_crop)
    return image[..., top:top + crop_height, left:left + crop_width].contiguous()


def apply_single_image_patch_crop(
    image: torch.Tensor,
    patch_size: int | tuple[int, int],
    random_crop: bool,
) -> torch.Tensor:
    return crop_tensor(image, patch_size=patch_size, random_crop=random_crop)


def apply_paired_patch_crop(
    input_image: torch.Tensor,
    target_image: torch.Tensor,
    patch_size: int | tuple[int, int],
    random_crop: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    patch_height, patch_width = normalize_patch_size(patch_size)
    height = min(input_image.shape[-2], target_image.shape[-2])
    width = min(input_image.shape[-1], target_image.shape[-1])
    crop_height = min(height, patch_height)
    crop_width = min(width, patch_width)
    top = choose_crop_start(height, crop_height, random_crop=random_crop)
    left = choose_crop_start(width, crop_width, random_crop=random_crop)
    return (
        input_image[..., top:top + crop_height, left:left + crop_width].contiguous(),
        target_image[..., top:top + crop_height, left:left + crop_width].contiguous(),
    )


def apply_single_image_augmentation(image: torch.Tensor) -> torch.Tensor:
    if random.random() < 0.5:
        image = torch.flip(image, dims=(-1,))
    if random.random() < 0.5:
        image = torch.flip(image, dims=(-2,))
    if random.random() < 0.5:
        image = torch.rot90(image, k=2, dims=(-2, -1))

    return image.contiguous()


def apply_paired_augmentation(input_image: torch.Tensor, target_image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if random.random() < 0.5:
        input_image = torch.flip(input_image, dims=(-1,))
        target_image = torch.flip(target_image, dims=(-1,))
    if random.random() < 0.5:
        input_image = torch.flip(input_image, dims=(-2,))
        target_image = torch.flip(target_image, dims=(-2,))
    if random.random() < 0.5:
        input_image = torch.rot90(input_image, k=2, dims=(-2, -1))
        target_image = torch.rot90(target_image, k=2, dims=(-2, -1))

    return input_image.contiguous(), target_image.contiguous()


def collate_paired_samples(
    batch: list[dict[str, torch.Tensor | str | tuple[int, int]]],
    size_divisor: int = 4,
) -> dict[str, torch.Tensor | list[str] | list[tuple[int, int]]]:
    heights = [int(sample["input"].shape[-2]) for sample in batch]
    widths = [int(sample["input"].shape[-1]) for sample in batch]
    target_height = align_size(max(heights), size_divisor)
    target_width = align_size(max(widths), size_divisor)

    inputs = []
    targets = []
    masks = []
    ids: list[str] = []
    input_paths: list[str] = []
    target_paths: list[str] = []
    original_sizes: list[tuple[int, int]] = []

    for sample in batch:
        input_tensor = sample["input"]
        target_tensor = sample["target"]
        height, width = sample["original_size"]

        inputs.append(pad_image_tensor(input_tensor, target_height, target_width))
        targets.append(pad_image_tensor(target_tensor, target_height, target_width))

        mask = torch.zeros((1, target_height, target_width), dtype=torch.float32)
        mask[:, :height, :width] = 1.0
        masks.append(mask)

        ids.append(sample["id"])
        input_paths.append(sample["input_path"])
        target_paths.append(sample["target_path"])
        original_sizes.append((height, width))

    return {
        "id": ids,
        "input_path": input_paths,
        "target_path": target_paths,
        "original_size": original_sizes,
        "input": torch.stack(inputs, dim=0),
        "target": torch.stack(targets, dim=0),
        "mask": torch.stack(masks, dim=0),
    }


def collate_self_supervised_samples(
    batch: list[dict[str, torch.Tensor | str | tuple[int, int]]],
    size_divisor: int = 16,
) -> dict[str, torch.Tensor | list[str] | list[tuple[int, int]]]:
    heights = [int(sample["image"].shape[-2]) for sample in batch]
    widths = [int(sample["image"].shape[-1]) for sample in batch]
    target_height = align_size(max(heights), size_divisor)
    target_width = align_size(max(widths), size_divisor)

    images = []
    masks = []
    ids: list[str] = []
    image_paths: list[str] = []
    original_sizes: list[tuple[int, int]] = []

    for sample in batch:
        image_tensor = sample["image"]
        height, width = sample["original_size"]

        images.append(pad_image_tensor(image_tensor, target_height, target_width))

        mask = torch.zeros((1, target_height, target_width), dtype=torch.float32)
        mask[:, :height, :width] = 1.0
        masks.append(mask)

        ids.append(sample["id"])
        image_paths.append(sample["image_path"])
        original_sizes.append((height, width))

    return {
        "id": ids,
        "image_path": image_paths,
        "original_size": original_sizes,
        "image": torch.stack(images, dim=0),
        "mask": torch.stack(masks, dim=0),
    }
