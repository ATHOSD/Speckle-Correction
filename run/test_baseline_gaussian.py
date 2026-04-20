from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run.common import (
    build_dataloader,
    build_model,
    compute_psnr,
    compute_ssim,
    default_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the Gaussian-filter baseline on the test split.")
    parser.add_argument("--split-file", type=str, default="artifacts/splits/default_split.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/baseline_gaussian.pt")
    parser.add_argument("--output", type=str, default="artifacts/results/baseline_gaussian_test.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = default_device(args.device)
    print(f"Using device: {device}")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = build_model(checkpoint.get("model_name", "baseline_gaussian")).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loader = build_dataloader(args.split_file, "test", args.image_size, args.batch_size, shuffle=False)

    mse_sum = 0.0
    psnr_sum = 0.0
    ssim_sum = 0.0
    total = 0

    with torch.no_grad():
        for batch in loader:
            inputs = batch["input"].to(device)
            targets = batch["target"].to(device)
            outputs = model(inputs)

            batch_size = inputs.size(0)
            total += batch_size
            mse_sum += torch.mean((outputs - targets) ** 2, dim=(1, 2, 3)).sum().item()
            for prediction, target in zip(outputs, targets):
                psnr_sum += compute_psnr(prediction, target)
                ssim_sum += compute_ssim(prediction, target)

    metrics = {
        "num_samples": total,
        "mse": mse_sum / max(total, 1),
        "psnr": psnr_sum / max(total, 1),
        "ssim": ssim_sum / max(total, 1),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved test metrics to {output_path}")


if __name__ == "__main__":
    main()
