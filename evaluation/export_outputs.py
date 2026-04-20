from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.common import build_dataloader, build_model, crop_to_size, default_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export model predictions on the test split while preserving each sample's original size."
    )
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--split-file", type=str, default="artifacts/splits/default_split.json")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="output")
    parser.add_argument("--format", type=str, default="png", choices=["png", "tiff"])
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def tensor_to_image(array: torch.Tensor) -> Image.Image:
    image = array.detach().cpu().clamp(0.0, 1.0).squeeze(0).numpy()
    image_uint8 = (image * 255.0).round().astype(np.uint8)
    return Image.fromarray(image_uint8, mode="L")


def main() -> None:
    args = parse_args()
    model_name = args.model.lower()
    checkpoint_path = args.checkpoint or f"artifacts/checkpoints/{model_name}.pt"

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
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".png" if args.format == "png" else ".tiff"
    saved = 0

    with torch.no_grad():
        for batch in loader:
            ids = batch["id"]
            inputs = batch["input"].to(device)
            outputs = model(inputs)

            for sample_id, output, original_size in zip(ids, outputs, batch["original_size"]):
                output_image = tensor_to_image(crop_to_size(output, original_size))
                output_path = output_dir / f"{sample_id}{suffix}"
                if args.format == "png":
                    output_image.save(output_path, format="PNG")
                else:
                    output_image.save(output_path, format="TIFF")
                saved += 1

    print(f"Saved {saved} corrected test images to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
