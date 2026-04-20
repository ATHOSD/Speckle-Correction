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
    parser = argparse.ArgumentParser(description="Create a checkpoint for the Gaussian-filter baseline.")
    parser.add_argument("--split-file", type=str, default="artifacts/splits/default_split.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/baseline_gaussian.pt")
    return parser.parse_args()


def evaluate(model, loader, criterion, device) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in loader:
            inputs = batch["input"].to(device)
            targets = batch["target"].to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            batch_size = inputs.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / max(total_samples, 1)


def main() -> None:
    args = parse_args()
    set_full_seed(args.seed)
    device = default_device(args.device)
    print(f"Using device: {device}")

    val_loader = build_dataloader(args.split_file, "val", args.image_size, args.batch_size, shuffle=False)
    model = build_model("baseline_gaussian").to(device)
    criterion = nn.MSELoss()
    val_loss = evaluate(model, val_loader, criterion, device)

    checkpoint_path = Path(args.checkpoint)
    save_checkpoint(
        checkpoint_path,
        {
            "model_name": "baseline_gaussian",
            "model_state_dict": model.state_dict(),
            "best_val_loss": val_loss,
            "image_size": args.image_size,
        },
    )
    print(f"gaussian_val_loss={val_loss:.6f}")
    print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()
