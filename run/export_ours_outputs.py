from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run.common import build_dataloader, build_model, default_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ours on the test split and export corrected images to an output folder."
    )
    parser.add_argument("--split-file", type=str, default="artifacts/splits/default_split.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/ours.pt")
    parser.add_argument("--output-dir", type=str, default="output")
    parser.add_argument(
        "--format",
        type=str,
        default="png",
        choices=["png", "tiff"],
        help="Image format used for exported corrected images.",
    )
    return parser.parse_args()


def tensor_to_image(array: torch.Tensor) -> Image.Image:
    image = array.detach().cpu().clamp(0.0, 1.0).squeeze(0).numpy()
    image_uint8 = (image * 255.0).round().astype(np.uint8)
    return Image.fromarray(image_uint8, mode="L")


def load_original_sizes(split_file: str) -> dict[str, tuple[int, int]]:
    payload = json.loads(Path(split_file).read_text(encoding="utf-8"))
    sizes: dict[str, tuple[int, int]] = {}

    for records in payload["splits"].values():
        for record in records:
            sample_id = record["id"]
            if sample_id in sizes:
                continue

            with Image.open(record["input_path"]) as original_image:
                sizes[sample_id] = original_image.size

    return sizes


def main() -> None:
    args = parse_args()
    device = default_device(args.device)
    print(f"Using device: {device}")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = build_model(checkpoint.get("model_name", "ours")).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loader = build_dataloader(args.split_file, "test", args.image_size, args.batch_size, shuffle=False)
    original_sizes = load_original_sizes(args.split_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    suffix = ".png" if args.format == "png" else ".tiff"

    with torch.no_grad():
        for batch in loader:
            ids = batch["id"]
            inputs = batch["input"].to(device)
            outputs = model(inputs)

            for sample_id, output in zip(ids, outputs):
                output_image = tensor_to_image(output)
                original_size = original_sizes.get(sample_id)
                if original_size is not None and output_image.size != original_size:
                    output_image = output_image.resize(original_size, Image.Resampling.BILINEAR)
                output_path = output_dir / f"{sample_id}{suffix}"
                if args.format == "png":
                    output_image.save(output_path, format="PNG")
                else:
                    output_image.save(output_path, format="TIFF")
                saved += 1

    print(f"Saved {saved} corrected test images to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
