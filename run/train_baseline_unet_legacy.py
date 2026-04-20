from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run.common import build_dataloader, build_model, default_device, save_checkpoint, set_full_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the legacy U-Net baseline speckle-correction model.")
    parser.add_argument("--split-file", type=str, default="artifacts/splits/default_split.json")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/baseline_unet_legacy.pt")
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    return parser.parse_args()


def run_epoch(model, loader, criterion, optimizer, device, training: bool) -> float:
    model.train(training)
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        inputs = batch["input"].to(device)
        targets = batch["target"].to(device)

        with torch.set_grad_enabled(training):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


def main() -> None:
    args = parse_args()
    set_full_seed(args.seed)
    device = default_device(args.device)
    print(f"Using device: {device}")

    train_loader = build_dataloader(args.split_file, "train", args.image_size, args.batch_size, shuffle=True)
    val_loader = build_dataloader(args.split_file, "val", args.image_size, args.batch_size, shuffle=False)

    model = build_model("baseline_unet_legacy").to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    checkpoint_path = Path(args.checkpoint)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, training=True)
        val_loss = run_epoch(model, val_loader, criterion, optimizer, device, training=False)
        print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val_loss - args.early_stop_min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(
                checkpoint_path,
                {
                    "model_name": "baseline_unet_legacy",
                    "model_state_dict": model.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                    "image_size": args.image_size,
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
