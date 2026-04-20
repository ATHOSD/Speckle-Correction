#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run.common import build_model, default_device
from data.utils import load_grayscale_image


INPUT_FOLDER = Path("/opt/localdata/data/usr-envs/dingyi/speckle_data/diffr")
OUTPUT_FOLDER = PROJECT_ROOT / "output" / "generated"


def save_image(array: np.ndarray, path: Path) -> None:
    Image.fromarray((array * 65535).round().astype(np.uint16)).save(path)


def main() -> None:
    device = default_device("cuda")
    print(f"Using device: {device}")

    checkpoint = torch.load(
        PROJECT_ROOT / "artifacts/checkpoints/ours.pt", map_location=device
    )
    model = build_model("ours").to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    tiff_files = sorted(INPUT_FOLDER.glob("diffr_*.tiff"))
    print(f"Found {len(tiff_files)} files to process.")

    for i, filepath in enumerate(tiff_files, 1):
        file_id = filepath.stem.split("_")[1]

        image = load_grayscale_image(filepath)
        x = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(x)

        out_arr = out.squeeze().cpu().numpy()
        save_image(out_arr, OUTPUT_FOLDER / f"generated_{file_id}.tiff")

        if i % 100 == 0 or i == len(tiff_files):
            print(f"[{i}/{len(tiff_files)}] processed {filepath.name}")

    print(f"Done. Saved to: {OUTPUT_FOLDER.resolve()}")


if __name__ == "__main__":
    main()
