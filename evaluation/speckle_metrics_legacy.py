#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.common import build_model, default_device, crop_to_size
from data.utils import load_grayscale_image
from data.dataset import collate_paired_samples

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 14,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "legend.fontsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
})

DIFFR_DIR = Path("/opt/localdata/data/usr-envs/dingyi/speckle_data/diffr")
DIREC_DIR = Path("/opt/localdata/data/usr-envs/dingyi/speckle_data/direc")


# ── image utils ──────────────────────────────────────────────────────────────

def read_tiff_raw(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path), dtype=np.float64)
    return arr[..., 0] if arr.ndim == 3 else arr


def normalize_zero_one(img: np.ndarray) -> np.ndarray:
    lo, hi = img.min(), img.max()
    return (img - lo) / (hi - lo + 1e-12)


def normalize_zero_mean_unit_std(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float64) - img.mean()
    std = img.std()
    return img / std if std > 1e-12 else np.zeros_like(img)


def signed_power_transform(img: np.ndarray, gamma: float) -> np.ndarray:
    gamma = max(gamma, 1e-6)
    return np.sign(img) * np.abs(img) ** gamma


def center_crop(img: np.ndarray, radius: int) -> np.ndarray:
    cy, cx = img.shape[0] // 2, img.shape[1] // 2
    return img[max(cy - radius, 0):cy + radius + 1, max(cx - radius, 0):cx + radius + 1]


def symmetric_display_limit(*imgs: np.ndarray, pct: float = 99.5) -> float:
    return max(float(np.percentile(np.concatenate([np.abs(i).ravel() for i in imgs]), pct)), 1e-6)


# ── metrics ───────────────────────────────────────────────────────────────────

def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = a.ravel().astype(np.float64); x -= x.mean()
    y = b.ravel().astype(np.float64); y -= y.mean()
    return float((x * y).sum() / (np.sqrt((x*x).sum() * (y*y).sum()) + 1e-12))


def fft2c(img: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft2(img))


def frc_curve(img1: np.ndarray, img2: np.ndarray):
    a, b = normalize_zero_mean_unit_std(img1), normalize_zero_mean_unit_std(img2)
    f1, f2 = fft2c(a), fft2c(b)
    h, w = a.shape
    y, x = np.indices((h, w))
    r = np.sqrt((x - (w-1)/2)**2 + (y - (h-1)/2)**2)
    r_int = np.floor(r).astype(int)
    max_r = min(h, w) // 2
    freqs, vals = [], []
    for rr in range(1, max_r):
        mask = r_int == rr
        if mask.sum() < 8:
            continue
        num = np.sum(f1[mask] * np.conj(f2[mask]))
        den = np.sqrt(np.sum(np.abs(f1[mask])**2) * np.sum(np.abs(f2[mask])**2))
        vals.append(float(np.abs(num) / (den + 1e-12)))
        freqs.append(rr / max_r)
    return np.array(freqs), np.array(vals)


def compute_psf_proxy(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    fa = fft2c(normalize_zero_mean_unit_std(img1))
    fb = fft2c(normalize_zero_mean_unit_std(img2))
    cc = np.fft.fftshift(np.real(np.fft.ifft2(np.conj(np.fft.ifftshift(fa)) * np.fft.ifftshift(fb))))
    cc /= np.abs(cc).max() + 1e-12
    return cc


def histogram_stats(left_stack, right_stack):
    matched = np.array([pearson_corr(a, b) for a, b in zip(left_stack, right_stack)])
    pairs = [(i, j) for i in range(len(left_stack)) for j in range(len(left_stack)) if i != j]
    nonmatched = np.array([pearson_corr(left_stack[i], right_stack[j]) for i, j in pairs])
    return matched, nonmatched


# ── model inference ───────────────────────────────────────────────────────────

class SingleSampleDataset(torch.utils.data.Dataset):
    def __init__(self, inp_path, tgt_path):
        self.inp_path = inp_path
        self.tgt_path = tgt_path

    def __len__(self): return 1

    def __getitem__(self, _):
        inp = load_grayscale_image(self.inp_path)
        tgt = load_grayscale_image(self.tgt_path)
        return {
            "id": "sample",
            "input_path": str(self.inp_path),
            "target_path": str(self.tgt_path),
            "input": torch.from_numpy(inp).unsqueeze(0),
            "target": torch.from_numpy(tgt).unsqueeze(0),
            "original_size": inp.shape,
        }


def infer(model, diffr_path: Path, direc_path: Path, device: torch.device):
    loader = DataLoader(
        SingleSampleDataset(diffr_path, direc_path),
        batch_size=1,
        collate_fn=partial(collate_paired_samples, size_divisor=4),
    )
    batch = next(iter(loader))
    orig_size = batch["original_size"][0]
    with torch.no_grad():
        out = model(batch["input"].to(device))
    inp_np = crop_to_size(batch["input"][0], orig_size).squeeze().numpy().astype(np.float64)
    gen_np = crop_to_size(out[0], orig_size).squeeze().cpu().numpy().astype(np.float64)
    ref_np = crop_to_size(batch["target"][0], orig_size).squeeze().numpy().astype(np.float64)
    return inp_np, gen_np, ref_np


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--example-id", type=str, default="0014")
    parser.add_argument("--checkpoint", type=str,
                        default=str(PROJECT_ROOT / "artifacts/checkpoints/baseline_unet_legacy.pt"))
    parser.add_argument("--hist-limit", type=int, default=48)
    parser.add_argument("--psf-crop-radius", type=int, default=48)
    parser.add_argument("--psf-gamma", type=float, default=0.35)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "output/speckle_metrics_legacy.png")
    return parser.parse_args()


def main():
    args = parse_args()
    device = default_device(args.device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model = build_model(ckpt.get("model_name", "baseline_unet_legacy")).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    sample_id = args.example_id.zfill(4)
    diffr_path = DIFFR_DIR / f"diffr_{sample_id}.tiff"
    direc_path = DIREC_DIR / f"direc_{sample_id}.tiff"
    diffr_img, generated_img, direc_img = infer(model, diffr_path, direc_path, device)

    # FRC
    frc_freq_od, frc_od = frc_curve(diffr_img, direc_img)
    frc_freq_gd, frc_gd = frc_curve(generated_img, direc_img)

    # PSF proxy
    psf_od = compute_psf_proxy(diffr_img, direc_img)
    psf_gd = compute_psf_proxy(generated_img, direc_img)
    cx = psf_od.shape[1] // 2
    x_axis = np.arange(psf_od.shape[1]) - cx
    line_od = psf_od[psf_od.shape[0] // 2, :]
    line_gd = psf_gd[psf_gd.shape[0] // 2, :]
    psf_od_disp = signed_power_transform(center_crop(psf_od, args.psf_crop_radius), args.psf_gamma)
    psf_gd_disp = signed_power_transform(center_crop(psf_gd, args.psf_crop_radius), args.psf_gamma)
    psf_vmax = symmetric_display_limit(psf_od_disp, psf_gd_disp)

    # histogram stats
    all_diffr = sorted(DIFFR_DIR.glob("diffr_*.tiff"))[:args.hist_limit]
    def _get_id(p): return re.search(r"diffr_(\d+)", p.stem).group(1)
    hist_ids = [_get_id(p) for p in all_diffr
                if (DIREC_DIR / f"direc_{_get_id(p)}.tiff").exists()]
    hist_ids = hist_ids[:args.hist_limit]

    print(f"Computing histogram stats over {len(hist_ids)} samples...")
    diffr_stack, direc_stack, gen_stack = [], [], []
    for hid in hist_ids:
        d, g, r = infer(model, DIFFR_DIR / f"diffr_{hid}.tiff", DIREC_DIR / f"direc_{hid}.tiff", device)
        diffr_stack.append(d); gen_stack.append(g); direc_stack.append(r)

    matched_od, nonmatched_od = histogram_stats(diffr_stack, direc_stack)
    matched_gd, nonmatched_gd = histogram_stats(gen_stack, direc_stack)

    out_dir = args.output.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output.stem

    def savefig(fig, suffix):
        path = out_dir / f"{stem}_{suffix}.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {path}")

    # ── Fig 1: 3 images ───────────────────────────────────────────────────────
    img_h, img_w = diffr_img.shape
    col_w = 5
    fig1, axes1 = plt.subplots(1, 3, figsize=(col_w * 3, col_w * img_h / img_w))
    for ax, img, title in zip(axes1, [diffr_img, generated_img, direc_img],
                               ["Diffraction", "Generated", "Direct"]):
        ax.imshow(normalize_zero_one(img), cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig1.tight_layout(pad=0.5, w_pad=2.0)
    savefig(fig1, "1_images")

    # ── Fig 2: 2 Pearson histograms ───────────────────────────────────────────
    fig2, (ax4, ax5) = plt.subplots(1, 2, figsize=(14, 5))
    bins = np.linspace(-1, 1, 31)
    for ax, nm, m, xlabel, title in [
        (ax4, nonmatched_od, matched_od, "Pearson correlation", "Diffraction vs Direct"),
        (ax5, nonmatched_gd, matched_gd, "Pearson correlation", "Generated vs Direct"),
    ]:
        ax.hist(nm, bins=bins, alpha=0.6, density=True, label="Non-matched")
        ax.hist(m,  bins=bins, alpha=0.6, density=True, label="Matched")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(True, alpha=0.25)
    fig2.tight_layout(pad=1.0)
    savefig(fig2, "2_pearson")

    # ── Fig 3: f, g (heatmaps) + i (line profile) ────────────────────────────
    fig3, (ax6, ax7, ax9) = plt.subplots(1, 3, figsize=(18, 5.5))
    im6 = ax6.imshow(psf_od_disp, cmap="RdBu_r", vmin=-psf_vmax, vmax=psf_vmax)
    ax6.axhline(psf_od_disp.shape[0]//2, color="white", linewidth=0.8, alpha=0.7)
    ax6.axvline(psf_od_disp.shape[1]//2, color="white", linewidth=0.8, alpha=0.7)
    ax6.set_xticks([]); ax6.set_yticks([])
    ax6.set_title("PSF Proxy: Diffraction vs Direct")
    plt.colorbar(im6, ax=ax6, fraction=0.046, pad=0.04)

    im7 = ax7.imshow(psf_gd_disp, cmap="RdBu_r", vmin=-psf_vmax, vmax=psf_vmax)
    ax7.axhline(psf_gd_disp.shape[0]//2, color="white", linewidth=0.8, alpha=0.7)
    ax7.axvline(psf_gd_disp.shape[1]//2, color="white", linewidth=0.8, alpha=0.7)
    ax7.set_xticks([]); ax7.set_yticks([])
    ax7.set_title("PSF Proxy: Generated vs Direct")
    plt.colorbar(im7, ax=ax7, fraction=0.046, pad=0.04)

    ax9.plot(x_axis, line_od, label="Original vs Direct", linewidth=2)
    ax9.plot(x_axis, line_gd, label="Generated vs Direct", linewidth=2)
    ax9.set_title("PSF Line Profile")
    ax9.set_xlabel("Pixel offset from center")
    ax9.set_ylabel("Normalized correlation")
    ax9.grid(True, alpha=0.25)
    ax9.legend()
    fig3.tight_layout(pad=1.0)
    savefig(fig3, "3_psf_line")

    # ── Fig 4: h (FRC) alone ──────────────────────────────────────────────────
    fig4, ax8 = plt.subplots(figsize=(7, 5))
    ax8.plot(frc_freq_od, frc_od, label="Original vs Direct", linewidth=2)
    ax8.plot(frc_freq_gd, frc_gd, label="Generated vs Direct", linewidth=2)
    ax8.set_title("Fourier Ring Correlation")
    ax8.set_xlabel("Normalized spatial frequency")
    ax8.set_ylabel("Ring correlation")
    ax8.set_ylim(0, 1.05)
    ax8.grid(True, alpha=0.25)
    ax8.legend()
    fig4.tight_layout(pad=1.0)
    savefig(fig4, "4_frc")

    # ── Combined figure ───────────────────────────────────────────────────────
    unit = 3.2
    fig_c = plt.figure(figsize=(18, unit * (2.2 + 1.2 + 1)))
    gs = gridspec.GridSpec(3, 3, figure=fig_c,
                           height_ratios=[2.2, 1.2, 1],
                           hspace=0.55, wspace=0.35)

    lkw = dict(fontsize=15, fontweight="bold", va="bottom", ha="left")

    def add_label(ax, letter):
        ax.text(-0.02, 1.18, letter, transform=ax.transAxes, **lkw)

    # Row 1: a=diffraction, b=generated, c=direct
    for col, (raw, title, lbl) in enumerate(zip(
        [diffr_img, generated_img, direc_img],
        ["Diffraction", "Generated", "Direct"],
        ["a", "b", "c"],
    )):
        ax = fig_c.add_subplot(gs[0, col])
        ax.imshow(normalize_zero_one(raw), cmap="gray")
        ax.set_title(title)
        ax.axis("off")
        add_label(ax, lbl)

    # Row 2: g=PSF ori, h=PSF gen, i=line profile
    ax_p1 = fig_c.add_subplot(gs[1, 0])
    imp1 = ax_p1.imshow(psf_od_disp, cmap="RdBu_r", vmin=-psf_vmax, vmax=psf_vmax)
    ax_p1.axhline(psf_od_disp.shape[0]//2, color="white", linewidth=0.8, alpha=0.7)
    ax_p1.axvline(psf_od_disp.shape[1]//2, color="white", linewidth=0.8, alpha=0.7)
    ax_p1.set_xticks([]); ax_p1.set_yticks([])
    ax_p1.set_title("PSF Proxy: Diffraction vs Direct")
    plt.colorbar(imp1, ax=ax_p1, fraction=0.046, pad=0.04)
    add_label(ax_p1, "g")

    ax_p2 = fig_c.add_subplot(gs[1, 1])
    imp2 = ax_p2.imshow(psf_gd_disp, cmap="RdBu_r", vmin=-psf_vmax, vmax=psf_vmax)
    ax_p2.axhline(psf_gd_disp.shape[0]//2, color="white", linewidth=0.8, alpha=0.7)
    ax_p2.axvline(psf_gd_disp.shape[1]//2, color="white", linewidth=0.8, alpha=0.7)
    ax_p2.set_xticks([]); ax_p2.set_yticks([])
    ax_p2.set_title("PSF Proxy: Generated vs Direct")
    plt.colorbar(imp2, ax=ax_p2, fraction=0.046, pad=0.04)
    add_label(ax_p2, "h")

    ax_ln = fig_c.add_subplot(gs[1, 2])
    ax_ln.plot(x_axis, line_od, label="Original vs Direct", linewidth=2)
    ax_ln.plot(x_axis, line_gd, label="Generated vs Direct", linewidth=2)
    ax_ln.set_title("PSF Line Profile")
    ax_ln.set_xlabel("Pixel offset from center")
    ax_ln.set_ylabel("Normalized correlation")
    ax_ln.grid(True, alpha=0.25)
    ax_ln.legend()
    add_label(ax_ln, "i")

    # Row 3: e=Pearson ori, f=Pearson gen, d=FRC
    bins = np.linspace(-1, 1, 31)
    for col, (nm, m, title, lbl) in enumerate([
        (nonmatched_od, matched_od, "Diffraction vs Direct", "e"),
        (nonmatched_gd, matched_gd, "Generated vs Direct", "f"),
    ]):
        ax = fig_c.add_subplot(gs[2, col])
        ax.hist(nm, bins=bins, alpha=0.6, density=True, label="Non-matched")
        ax.hist(m,  bins=bins, alpha=0.6, density=True, label="Matched")
        ax.set_title(title)
        ax.set_xlabel("Pearson correlation")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(True, alpha=0.25)
        add_label(ax, lbl)

    ax_fr = fig_c.add_subplot(gs[2, 2])
    ax_fr.plot(frc_freq_od, frc_od, label="Original vs Direct", linewidth=2)
    ax_fr.plot(frc_freq_gd, frc_gd, label="Generated vs Direct", linewidth=2)
    ax_fr.set_title("Fourier Ring Correlation")
    ax_fr.set_xlabel("Normalized spatial frequency")
    ax_fr.set_ylabel("Ring correlation")
    ax_fr.set_ylim(0, 1.05)
    ax_fr.grid(True, alpha=0.25)
    ax_fr.legend()
    add_label(ax_fr, "d")

    fig_c.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig_c)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
