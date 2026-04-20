from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import SelfSupervisedSpeckleDataset
from model.ssl_pretrain import MaskedAutoencoderUNet
from run.common import default_device, save_checkpoint, set_full_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Self-supervised masked pretraining for the encoder used in ours.")
    parser.add_argument("--split-file", type=str, default="artifacts/splits/default_split.json")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/ours_ssl_pretrain.pt")
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--mask-ratio", type=float, default=0.6)
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["input", "target"],
        default=["input"],
        help="Which split sources to use for SSL pretraining. Default uses only diffr/input images.",
    )
    return parser.parse_args()


def build_ssl_dataloader(
    split_file: str,
    split: str,
    image_size: int,
    batch_size: int,
    shuffle: bool,
    sources: tuple[str, ...],
) -> DataLoader:
    dataset = SelfSupervisedSpeckleDataset(
        split_file=split_file,
        split=split,
        image_size=image_size,
        sources=sources,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def create_patch_mask(
    batch_size: int,
    height: int,
    width: int,
    patch_size: int,
    mask_ratio: float,
    device: torch.device,
) -> torch.Tensor:
    if patch_size <= 0:
        raise ValueError("patch_size must be positive.")
    if not 0.0 < mask_ratio < 1.0:
        raise ValueError("mask_ratio must be between 0 and 1.")
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError("image_size must be divisible by patch_size.")

    grid_h = height // patch_size
    grid_w = width // patch_size
    num_patches = grid_h * grid_w
    num_masked = max(1, int(round(num_patches * mask_ratio)))

    patch_mask = torch.zeros(batch_size, num_patches, device=device)
    for idx in range(batch_size):
        masked_indices = torch.randperm(num_patches, device=device)[:num_masked]
        patch_mask[idx, masked_indices] = 1.0

    patch_mask = patch_mask.view(batch_size, 1, grid_h, grid_w)
    pixel_mask = patch_mask.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)
    return pixel_mask


def masked_mse_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    squared_error = (prediction - target) ** 2
    weighted_error = squared_error * mask
    return weighted_error.sum() / mask.sum().clamp_min(1.0)


def run_epoch(
    model: MaskedAutoencoderUNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    patch_size: int,
    mask_ratio: float,
    training: bool,
) -> float:
    model.train(training)
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        images = batch["image"].to(device)
        mask = create_patch_mask(
            batch_size=images.size(0),
            height=images.size(2),
            width=images.size(3),
            patch_size=patch_size,
            mask_ratio=mask_ratio,
            device=device,
        )
        masked_images = images * (1.0 - mask)

        with torch.set_grad_enabled(training):
            reconstruction = model(masked_images)
            loss = masked_mse_loss(reconstruction, images, mask)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


def main() -> None:
    args = parse_args()
    set_full_seed(args.seed)
    device = default_device(args.device)
    print(f"Using device: {device}")
    print(f"SSL sources: {', '.join(args.sources)}")

    ssl_sources = tuple(args.sources)
    train_loader = build_ssl_dataloader(
        args.split_file, "train", args.image_size, args.batch_size, shuffle=True, sources=ssl_sources
    )
    val_loader = build_ssl_dataloader(
        args.split_file, "val", args.image_size, args.batch_size, shuffle=False, sources=ssl_sources
    )

    model = MaskedAutoencoderUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    checkpoint_path = Path(args.checkpoint)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            patch_size=args.patch_size,
            mask_ratio=args.mask_ratio,
            training=True,
        )
        val_loss = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            device=device,
            patch_size=args.patch_size,
            mask_ratio=args.mask_ratio,
            training=False,
        )
        print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val_loss - args.early_stop_min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(
                checkpoint_path,
                {
                    "model_name": "ours_ssl_pretrain",
                    "model_state_dict": model.state_dict(),
                    "encoder_state_dict": model.encoder.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                    "image_size": args.image_size,
                    "patch_size": args.patch_size,
                    "mask_ratio": args.mask_ratio,
                    "sources": list(args.sources),
                },
            )
            print(f"Saved checkpoint to {checkpoint_path}")
        else:
            stale_epochs += 1
            if stale_epochs >= args.early_stop_patience:
                print(
                    "Early stopping triggered "
                    f"(best_epoch={best_epoch}, best_val_loss={best_val_loss:.6f})."
                )
                break


if __name__ == "__main__":
    main()
