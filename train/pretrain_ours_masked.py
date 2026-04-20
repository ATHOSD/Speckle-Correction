from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.ssl_pretrain import MaskedAutoencoderUNet
from pipeline.common import build_ssl_dataloader, default_device, masked_mse_loss, save_checkpoint, set_full_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Self-supervised masked pretraining on original-size images.")
    parser.add_argument("--split-file", type=str, default="artifacts/splits/default_split.json")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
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
    parser.add_argument("--disable-augmentation", action="store_true")
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def create_patch_mask(
    batch_size: int,
    height: int,
    width: int,
    patch_size: int,
    mask_ratio: float,
    valid_mask: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if patch_size <= 0:
        raise ValueError("patch_size must be positive.")
    if not 0.0 < mask_ratio < 1.0:
        raise ValueError("mask_ratio must be between 0 and 1.")
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError("Padded batch size must be divisible by patch_size.")

    grid_h = height // patch_size
    grid_w = width // patch_size
    valid_patch_mask = torch.nn.functional.avg_pool2d(valid_mask, kernel_size=patch_size, stride=patch_size)
    valid_patch_mask = (valid_patch_mask == 1.0).view(batch_size, -1)

    patch_mask = torch.zeros(batch_size, grid_h * grid_w, device=device)
    for idx in range(batch_size):
        valid_indices = torch.nonzero(valid_patch_mask[idx], as_tuple=False).flatten()
        num_masked = max(1, int(round(valid_indices.numel() * mask_ratio)))
        masked_selection = valid_indices[torch.randperm(valid_indices.numel(), device=device)[:num_masked]]
        patch_mask[idx, masked_selection] = 1.0

    patch_mask = patch_mask.view(batch_size, 1, grid_h, grid_w)
    return patch_mask.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)


def run_epoch(
    model: MaskedAutoencoderUNet,
    loader,
    optimizer: torch.optim.Optimizer | None,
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
        valid_mask = batch["mask"].to(device)
        mask = create_patch_mask(
            batch_size=images.size(0),
            height=images.size(2),
            width=images.size(3),
            patch_size=patch_size,
            mask_ratio=mask_ratio,
            valid_mask=valid_mask,
            device=device,
        )
        masked_images = images * (1.0 - mask)

        with torch.set_grad_enabled(training):
            reconstruction = model(masked_images)
            loss = masked_mse_loss(reconstruction, images, mask * valid_mask)
            if training and optimizer is not None:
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
        args.split_file,
        "train",
        args.batch_size,
        shuffle=True,
        sources=ssl_sources,
        size_divisor=args.patch_size,
        augment=not args.disable_augmentation,
        patch_size=args.crop_size,
        random_patch=True,
        num_workers=args.num_workers,
    )
    val_loader = build_ssl_dataloader(
        args.split_file,
        "val",
        args.batch_size,
        shuffle=False,
        sources=ssl_sources,
        size_divisor=args.patch_size,
        patch_size=args.crop_size,
        random_patch=False,
        num_workers=args.num_workers,
    )

    model = MaskedAutoencoderUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    checkpoint_path = Path(args.checkpoint)
    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device, args.patch_size, args.mask_ratio, True)
        val_loss = run_epoch(model, val_loader, None, device, args.patch_size, args.mask_ratio, False)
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
                    "patch_size": args.patch_size,
                    "mask_ratio": args.mask_ratio,
                    "sources": list(args.sources),
                    "input_mode": "original_size",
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
