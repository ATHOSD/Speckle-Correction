from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.common import (
    build_dataloader,
    build_model,
    default_device,
    masked_mse_loss,
    save_checkpoint,
    set_full_seed,
)

TRAINABLE_MODELS = {"baseline_cnn", "baseline_resnet", "baseline_unet", "baseline_unet_legacy", "ours"}
NON_TRAINABLE_MODELS = {"baseline_identity", "baseline_gaussian"}


def parse_patch_size(value: str) -> int | None:
    if value.lower() in {"none", "null", "full"}:
        return None
    patch_size = int(value)
    if patch_size <= 0:
        raise argparse.ArgumentTypeError("patch-size must be a positive integer or 'none'.")
    return patch_size

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a supervised speckle-correction model on original-size images.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--split-file", type=str, default="artifacts/splits/default_split.json")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=100)
    parser.add_argument("--early-stop-min-delta", type=float, default=0)
    parser.add_argument("--disable-augmentation", action="store_true")
    parser.add_argument("--patch-size", type=parse_patch_size, default="none")
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def run_epoch(
    model: torch.nn.Module,
    loader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    training: bool,
) -> float:
    model.train(training)
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        inputs = batch["input"].to(device)
        targets = batch["target"].to(device)
        mask = batch["mask"].to(device)

        with torch.set_grad_enabled(training):
            outputs = model(inputs)
            loss = masked_mse_loss(outputs, targets, mask)
            if training and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


def main() -> None:
    args = parse_args()
    model_name = args.model.lower()
    checkpoint_path = Path(args.checkpoint or f"artifacts/checkpoints/{model_name}.pt")

    set_full_seed(args.seed)
    device = default_device(args.device)
    print(f"Using device: {device}")
    print(f"Training model: {model_name}")

    if model_name not in TRAINABLE_MODELS | NON_TRAINABLE_MODELS:
        raise ValueError(f"Unsupported model '{model_name}'.")

    model = build_model(model_name).to(device)

    if model_name in NON_TRAINABLE_MODELS:
        save_checkpoint(
            checkpoint_path,
            {
                "model_name": model_name,
                "model_state_dict": model.state_dict(),
                "best_val_loss": None,
                "best_epoch": 0,
                "input_mode": "original_size",
            },
        )
        print(f"Saved static checkpoint to {checkpoint_path}")
        return

    train_loader = build_dataloader(
        args.split_file,
        "train",
        args.batch_size,
        shuffle=True,
        augment=not args.disable_augmentation,
        patch_size=args.patch_size,
        random_patch=True,
        num_workers=args.num_workers,
    )
    val_loader = build_dataloader(
        args.split_file,
        "val",
        args.batch_size,
        shuffle=False,
        patch_size=args.patch_size,
        random_patch=False,
        num_workers=args.num_workers,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device, training=True)
        val_loss = run_epoch(model, val_loader, optimizer=None, device=device, training=False)
        print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val_loss - args.early_stop_min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(
                checkpoint_path,
                {
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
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
