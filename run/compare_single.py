#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import pearsonr
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.common import build_model, default_device, build_dataloader, crop_to_size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare ours model output vs reference for a single sample.")
    parser.add_argument("--id", type=str, required=True, help="Sample ID, e.g. 0196 or 1032")
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/ours.pt")
    parser.add_argument("--output", type=str, default=None, help="Output PNG path. Defaults to output/compare_<id>.png")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def calculate_pcc(img1: np.ndarray, img2: np.ndarray) -> float:
    return float(pearsonr(img1.flatten(), img2.flatten())[0])


def main() -> None:
    args = parse_args()
    sample_id = args.id.zfill(4)

    device = default_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_name = checkpoint.get("model_name", "ours")
    model = build_model(model_name).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # find the record in split file
    import json
    split_data = json.load(open(PROJECT_ROOT / "artifacts/splits/default_split.json"))
    record = None
    for split_records in split_data["splits"].values():
        for r in split_records:
            if r["id"] == sample_id:
                record = r
                break

    if record is None:
        raise SystemExit(f"Sample ID {sample_id} not found in split file.")

    # use official pipeline dataloader for single sample
    from data.dataset import PairedSpeckleDataset
    from data.utils import load_grayscale_image
    from data.dataset import collate_paired_samples
    from functools import partial

    class SingleSampleDataset(torch.utils.data.Dataset):
        def __init__(self, rec):
            self.rec = rec
        def __len__(self):
            return 1
        def __getitem__(self, _):
            inp = load_grayscale_image(self.rec["input_path"])
            tgt = load_grayscale_image(self.rec["target_path"])
            return {
                "id": self.rec["id"],
                "input_path": self.rec["input_path"],
                "target_path": self.rec["target_path"],
                "input": torch.from_numpy(inp).unsqueeze(0),
                "target": torch.from_numpy(tgt).unsqueeze(0),
                "original_size": inp.shape,
            }

    from torch.utils.data import DataLoader
    loader = DataLoader(SingleSampleDataset(record), batch_size=1,
                        collate_fn=partial(collate_paired_samples, size_divisor=4))
    batch = next(iter(loader))
    orig_size = batch["original_size"][0]
    inp_t = batch["input"].to(device)
    tgt_t = batch["target"].to(device)

    with torch.no_grad():
        out_t = model(inp_t)

    original  = crop_to_size(inp_t[0], orig_size).squeeze().cpu().numpy()
    generated = crop_to_size(out_t[0], orig_size).squeeze().cpu().numpy()
    reference = crop_to_size(tgt_t[0], orig_size).squeeze().cpu().numpy()

    ssim_gen_ref = ssim(generated, reference, data_range=1)
    psnr_gen_ref = psnr(generated, reference, data_range=1)
    pcc_gen_ref  = calculate_pcc(generated, reference)

    ssim_ori_ref = ssim(original, reference, data_range=1)
    psnr_ori_ref = psnr(original, reference, data_range=1)
    pcc_ori_ref  = calculate_pcc(original, reference)

    ssim_ori_gen = ssim(original, generated, data_range=1)
    psnr_ori_gen = psnr(original, generated, data_range=1)
    pcc_ori_gen  = calculate_pcc(original, generated)

    print(f"Generated vs Reference — SSIM: {ssim_gen_ref:.4f}  PSNR: {psnr_gen_ref:.4f}  PCC: {pcc_gen_ref:.4f}")
    print(f"Original  vs Reference — SSIM: {ssim_ori_ref:.4f}  PSNR: {psnr_ori_ref:.4f}  PCC: {pcc_ori_ref:.4f}")
    print(f"Original  vs Generated — SSIM: {ssim_ori_gen:.4f}  PSNR: {psnr_ori_gen:.4f}  PCC: {pcc_ori_gen:.4f}")

    h, w = original.shape
    panel_w = 4
    panel_h = panel_w * h / w
    fig, axes = plt.subplots(1, 3, figsize=(panel_w * 3 + 1, panel_h + 1.5))
    for ax, img, title in zip(axes, [original, generated, reference], ["Original (diffr)", "Generated (ours)", "Reference (direc)"]):
        ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=13)
        ax.axis("off")

    fig.suptitle(
        f"Sample {sample_id}\n"
        f"Gen vs Ref — SSIM: {ssim_gen_ref:.4f}  PSNR: {psnr_gen_ref:.4f}  PCC: {pcc_gen_ref:.4f}\n"
        f"Ori vs Ref — SSIM: {ssim_ori_ref:.4f}  PSNR: {psnr_ori_ref:.4f}  PCC: {pcc_ori_ref:.4f}",
        fontsize=11, y=1.02,
    )
    plt.tight_layout()

    output_path = Path(args.output) if args.output else PROJECT_ROOT / "output" / "comparisons" / f"compare_{sample_id}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
