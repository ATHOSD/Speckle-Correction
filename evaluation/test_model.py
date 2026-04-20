from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.common import (
    build_dataloader,
    build_model,
    compute_pcc,
    compute_psnr,
    compute_ssim,
    crop_to_size,
    default_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a model on the test split with original-size outputs.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--split-file", type=str, default="artifacts/splits/default_split.json")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def summarize_numeric_metrics(
    left_images: list[torch.Tensor],
    right_images: list[torch.Tensor],
) -> dict[str, float]:
    mse_sum = 0.0
    pcc_sum = 0.0
    psnr_sum = 0.0
    ssim_sum = 0.0
    total = 0

    for left, right in zip(left_images, right_images):
        mse_sum += torch.mean((left - right) ** 2).item()
        pcc_sum += compute_pcc(left, right)
        psnr_sum += compute_psnr(left, right)
        ssim_sum += compute_ssim(left, right)
        total += 1

    return {
        "num_samples": total,
        "mse": mse_sum / max(total, 1),
        "pcc": pcc_sum / max(total, 1),
        "psnr": psnr_sum / max(total, 1),
        "ssim": ssim_sum / max(total, 1),
    }


def main() -> None:
    args = parse_args()
    model_name = args.model.lower()
    checkpoint_path = args.checkpoint or f"artifacts/checkpoints/{model_name}.pt"
    output_path = Path(args.output or f"artifacts/results/{model_name}_test.json")

    device = default_device(args.device)
    print(f"Using device: {device}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model(checkpoint.get("model_name", model_name)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loader = build_dataloader(
        args.split_file,
        "test",
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    diffraction_images_torch: list[torch.Tensor] = []
    generated_images_torch: list[torch.Tensor] = []
    direct_images_torch: list[torch.Tensor] = []

    with torch.no_grad():
        for batch in loader:
            inputs = batch["input"].to(device)
            targets = batch["target"].to(device)
            outputs = model(inputs)

            for input_tensor, output, target, original_size in zip(inputs, outputs, targets, batch["original_size"]):
                cropped_diffraction = crop_to_size(input_tensor, original_size).detach().cpu()
                cropped_generated = crop_to_size(output, original_size).detach().cpu()
                cropped_direct = crop_to_size(target, original_size).detach().cpu()

                diffraction_images_torch.append(cropped_diffraction)
                generated_images_torch.append(cropped_generated)
                direct_images_torch.append(cropped_direct)

    generated_numeric_metrics = summarize_numeric_metrics(generated_images_torch, direct_images_torch)
    diffraction_numeric_metrics = summarize_numeric_metrics(diffraction_images_torch, direct_images_torch)

    metrics = {
        "num_samples": generated_numeric_metrics["num_samples"],
        "diffraction_vs_direct": diffraction_numeric_metrics,
        "generated_vs_direct": generated_numeric_metrics,
        "improvement_over_diffraction": {
            "delta_mse": diffraction_numeric_metrics["mse"] - generated_numeric_metrics["mse"],
            "delta_pcc": generated_numeric_metrics["pcc"] - diffraction_numeric_metrics["pcc"],
            "delta_psnr": generated_numeric_metrics["psnr"] - diffraction_numeric_metrics["psnr"],
            "delta_ssim": generated_numeric_metrics["ssim"] - diffraction_numeric_metrics["ssim"],
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved test metrics to {output_path}")


if __name__ == "__main__":
    main()
