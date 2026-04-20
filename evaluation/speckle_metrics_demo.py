from __future__ import annotations

import argparse
import re
from pathlib import Path

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "numpy is required to compute FRC, Pearson histograms, and PSF proxy. "
        "Please run this script in your project Python environment after installing numpy."
    ) from exc

try:
    from PIL import Image
except ImportError as exc:
    raise SystemExit(
        "Pillow is required to read TIFF files. "
        "Please run this script in your project Python environment after installing pillow."
    ) from exc

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit(
        "matplotlib is required to generate validation plots. "
        "Please run this script in your project Python environment after installing matplotlib."
    ) from exc


DEFAULT_EXAMPLE_ID = "0526"


def natural_key(text: str):
    return [int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", text)]


def read_tiff(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path), dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


def normalize_zero_mean_unit_std(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float64)
    img = img - np.mean(img)
    std = np.std(img)
    if std < 1e-12:
        return np.zeros_like(img)
    return img / std


def normalize_zero_one(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float64)
    img_min = float(np.min(img))
    img_max = float(np.max(img))
    if img_max - img_min < 1e-12:
        return np.zeros_like(img)
    return (img - img_min) / (img_max - img_min)


def signed_power_transform(img: np.ndarray, gamma: float) -> np.ndarray:
    gamma = max(float(gamma), 1e-6)
    return np.sign(img) * (np.abs(img) ** gamma)


def center_crop(img: np.ndarray, radius_y: int, radius_x: int | None = None) -> np.ndarray:
    if radius_x is None:
        radius_x = radius_y
    h, w = img.shape
    cy, cx = h // 2, w // 2
    y0 = max(cy - radius_y, 0)
    y1 = min(cy + radius_y + 1, h)
    x0 = max(cx - radius_x, 0)
    x1 = min(cx + radius_x + 1, w)
    return img[y0:y1, x0:x1]


def symmetric_display_limit(*imgs: np.ndarray, percentile: float = 99.5) -> float:
    values = np.concatenate([np.abs(img).ravel() for img in imgs])
    vmax = float(np.percentile(values, percentile))
    return max(vmax, 1e-6)


def fft2c(img: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft2(img))


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = a.ravel().astype(np.float64)
    y = b.ravel().astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    denom = np.sqrt((x * x).sum() * (y * y).sum()) + 1e-12
    return float((x * y).sum() / denom)


def frc_curve(img1: np.ndarray, img2: np.ndarray):
    a = normalize_zero_mean_unit_std(img1)
    b = normalize_zero_mean_unit_std(img2)
    f1 = fft2c(a)
    f2 = fft2c(b)

    h, w = a.shape
    y, x = np.indices((h, w))
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r_int = np.floor(r).astype(int)
    max_r = min(h, w) // 2

    freqs = []
    frc_vals = []
    for rr in range(1, max_r):
        mask = r_int == rr
        if np.count_nonzero(mask) < 8:
            continue
        num = np.sum(f1[mask] * np.conj(f2[mask]))
        den = np.sqrt(np.sum(np.abs(f1[mask]) ** 2) * np.sum(np.abs(f2[mask]) ** 2))
        frc_vals.append(float(np.abs(num) / (den + 1e-12)))
        freqs.append(rr / max_r)

    return np.asarray(freqs), np.asarray(frc_vals)


def compute_psf_proxy(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    a = normalize_zero_mean_unit_std(img1)
    b = normalize_zero_mean_unit_std(img2)
    fa = fft2c(a)
    fb = fft2c(b)
    cc = np.fft.fftshift(
        np.real(np.fft.ifft2(np.conj(np.fft.ifftshift(fa)) * np.fft.ifftshift(fb)))
    )
    cc /= np.max(np.abs(cc)) + 1e-12
    return cc


def collect_ids(folder: Path, prefix: str) -> dict[str, Path]:
    mapping = {}
    for path in folder.glob(f"{prefix}_*.tif*"):
        stem = path.stem
        match = re.fullmatch(rf"{re.escape(prefix)}_(\d+)", stem)
        if match:
            mapping[match.group(1)] = path
    return mapping


def choose_example_id(ids: list[str], explicit_id: str | None) -> str:
    if explicit_id is not None:
        if explicit_id not in ids:
            sample_preview = ", ".join(ids[:10])
            raise ValueError(
                f"Example id {explicit_id} not found in common ids. "
                f"Available examples include: {sample_preview}"
            )
        return explicit_id
    return ids[len(ids) // 2]


def build_nonmatched_pairs(limit: int) -> list[tuple[int, int]]:
    pairs = []
    for i in range(limit):
        for j in range(limit):
            if i != j:
                pairs.append((i, j))
    return pairs


def histogram_stats(left_stack: np.ndarray, right_stack: np.ndarray):
    matched = np.array([pearson_corr(a, b) for a, b in zip(left_stack, right_stack)], dtype=np.float64)
    nonmatched_pairs = build_nonmatched_pairs(len(left_stack))
    nonmatched = np.array(
        [pearson_corr(left_stack[i], right_stack[j]) for i, j in nonmatched_pairs],
        dtype=np.float64,
    )
    return matched, nonmatched


def load_common_triplets(diffr_dir: Path, direc_dir: Path, generated_dir: Path):
    diffr_map = collect_ids(diffr_dir, "diffr")
    direc_map = collect_ids(direc_dir, "direc")
    generated_map = collect_ids(generated_dir, "generated")
    common_ids = sorted(set(diffr_map) & set(direc_map) & set(generated_map), key=natural_key)
    if not common_ids:
        raise RuntimeError("No common ids found across diffr/, direc/, and generated/.")
    return common_ids, diffr_map, direc_map, generated_map


def main():
    parser = argparse.ArgumentParser(description="Validate diffr vs direc and generated vs direc using FRC, Pearson histogram, and PSF proxy.")
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent

    parser.add_argument("--diffr_dir", type=Path, default=project_root / "diffr", help="Folder containing diffr_XXXX.tiff")
    parser.add_argument("--direc_dir", type=Path, default=project_root / "direc", help="Folder containing direc_XXXX.tiff")
    parser.add_argument("--generated_dir", type=Path, default=project_root / "generated", help="Folder containing generated_XXXX.tiff")
    parser.add_argument(
        "--example_id",
        type=str,
        default=DEFAULT_EXAMPLE_ID,
        help=f"Common numeric id to visualize, e.g. 1032. Default: {DEFAULT_EXAMPLE_ID}",
    )
    parser.add_argument("--hist_limit", type=int, default=48, help="Max number of common ids used for histogram statistics")
    parser.add_argument("--out_png", type=Path, default=script_dir / "speckle_metrics_validation.png", help="Output figure path")
    parser.add_argument(
        "--psf_crop_radius",
        type=int,
        default=48,
        help="Half-width of the PSF center crop used for panels (g) and (h).",
    )
    parser.add_argument(
        "--psf_gamma",
        type=float,
        default=0.35,
        help="Display-only gamma for PSF visualization. Smaller values enhance weak sidelobes.",
    )
    parser.add_argument(
        "--list_ids",
        action="store_true",
        help="Print all common ids shared by diffr/, direc/, and generated/, then exit.",
    )
    args = parser.parse_args()

    common_ids, diffr_map, direc_map, generated_map = load_common_triplets(
        args.diffr_dir, args.direc_dir, args.generated_dir
    )
    if args.list_ids:
        print("Common ids:")
        print(" ".join(common_ids))
        return

    example_id = choose_example_id(common_ids, args.example_id)

    diffr_img = read_tiff(diffr_map[example_id])
    direc_img = read_tiff(direc_map[example_id])
    generated_img = read_tiff(generated_map[example_id])

    frc_freq_od, frc_od = frc_curve(diffr_img, direc_img)
    frc_freq_gd, frc_gd = frc_curve(generated_img, direc_img)

    psf_od = compute_psf_proxy(diffr_img, direc_img)
    psf_gd = compute_psf_proxy(generated_img, direc_img)
    cy, cx = psf_od.shape[0] // 2, psf_od.shape[1] // 2
    x_axis = np.arange(psf_od.shape[1]) - cx
    line_od = psf_od[cy, :]
    line_gd = psf_gd[cy, :]
    psf_od_crop = center_crop(psf_od, args.psf_crop_radius)
    psf_gd_crop = center_crop(psf_gd, args.psf_crop_radius)
    psf_od_disp = signed_power_transform(psf_od_crop, args.psf_gamma)
    psf_gd_disp = signed_power_transform(psf_gd_crop, args.psf_gamma)
    psf_vmax = symmetric_display_limit(psf_od_disp, psf_gd_disp)

    hist_ids = common_ids[: min(args.hist_limit, len(common_ids))]
    diffr_stack = np.stack([read_tiff(diffr_map[idx]) for idx in hist_ids], axis=0)
    direc_stack = np.stack([read_tiff(direc_map[idx]) for idx in hist_ids], axis=0)
    generated_stack = np.stack([read_tiff(generated_map[idx]) for idx in hist_ids], axis=0)

    matched_od, nonmatched_od = histogram_stats(diffr_stack, direc_stack)
    matched_gd, nonmatched_gd = histogram_stats(generated_stack, direc_stack)

    fig = plt.figure(figsize=(17, 13))

    ax1 = plt.subplot(3, 3, 1)
    ax1.imshow(normalize_zero_one(diffr_img), cmap="gray")
    ax1.set_title(f"(a) Original diffraction\nid={example_id}")
    ax1.axis("off")

    ax2 = plt.subplot(3, 3, 2)
    ax2.imshow(normalize_zero_one(generated_img), cmap="gray")
    ax2.set_title(f"(b) Network output\nid={example_id}")
    ax2.axis("off")

    ax3 = plt.subplot(3, 3, 3)
    ax3.imshow(normalize_zero_one(direc_img), cmap="gray")
    ax3.set_title(f"(c) Direct image\nid={example_id}")
    ax3.axis("off")

    ax4 = plt.subplot(3, 3, 4)
    ax4.plot(frc_freq_od, frc_od, label="Original vs Direct", linewidth=2)
    ax4.plot(frc_freq_gd, frc_gd, label="Generated vs Direct", linewidth=2)
    ax4.set_title("(d) FRC")
    ax4.set_xlabel("Normalized spatial frequency")
    ax4.set_ylabel("Ring correlation")
    ax4.set_ylim(0, 1.05)
    ax4.grid(True, alpha=0.3)
    ax4.legend()

    ax5 = plt.subplot(3, 3, 5)
    bins = np.linspace(-1, 1, 31)
    ax5.hist(nonmatched_od, bins=bins, alpha=0.6, density=True, label="Non-matched")
    ax5.hist(matched_od, bins=bins, alpha=0.6, density=True, label="Matched")
    ax5.set_title("(e) Pearson histogram\nOriginal vs Direct")
    ax5.set_xlabel("Pearson correlation")
    ax5.set_ylabel("Density")
    ax5.legend()

    ax6 = plt.subplot(3, 3, 6)
    ax6.hist(nonmatched_gd, bins=bins, alpha=0.6, density=True, label="Non-matched")
    ax6.hist(matched_gd, bins=bins, alpha=0.6, density=True, label="Matched")
    ax6.set_title("(f) Pearson histogram\nGenerated vs Direct")
    ax6.set_xlabel("Pearson correlation")
    ax6.set_ylabel("Density")
    ax6.legend()

    ax7 = plt.subplot(3, 3, 7)
    im7 = ax7.imshow(psf_od_disp, cmap="RdBu_r", vmin=-psf_vmax, vmax=psf_vmax)
    ax7.set_title(
        "(g) PSF proxy center crop\nOriginal vs Direct"
        f"\n|offset| <= {args.psf_crop_radius}px, gamma={args.psf_gamma:g}"
    )
    ax7.axhline(psf_od_disp.shape[0] // 2, color="white", linewidth=0.6, alpha=0.7)
    ax7.axvline(psf_od_disp.shape[1] // 2, color="white", linewidth=0.6, alpha=0.7)
    ax7.set_xticks([])
    ax7.set_yticks([])
    plt.colorbar(im7, ax=ax7, fraction=0.046, pad=0.04)

    ax8 = plt.subplot(3, 3, 8)
    im8 = ax8.imshow(psf_gd_disp, cmap="RdBu_r", vmin=-psf_vmax, vmax=psf_vmax)
    ax8.set_title(
        "(h) PSF proxy center crop\nGenerated vs Direct"
        f"\n|offset| <= {args.psf_crop_radius}px, gamma={args.psf_gamma:g}"
    )
    ax8.axhline(psf_gd_disp.shape[0] // 2, color="white", linewidth=0.6, alpha=0.7)
    ax8.axvline(psf_gd_disp.shape[1] // 2, color="white", linewidth=0.6, alpha=0.7)
    ax8.set_xticks([])
    ax8.set_yticks([])
    plt.colorbar(im8, ax=ax8, fraction=0.046, pad=0.04)

    ax9 = plt.subplot(3, 3, 9)
    ax9.plot(x_axis, line_od, label="Original vs Direct", linewidth=2)
    ax9.plot(x_axis, line_gd, label="Generated vs Direct", linewidth=2)
    ax9.set_title("(i) Central line-profile of PSF proxy")
    ax9.set_xlabel("Pixel offset from center")
    ax9.set_ylabel("Normalized correlation")
    ax9.grid(True, alpha=0.3)
    ax9.legend()

    fig.suptitle(
        "Speckle metrics validation: original diffraction / network output / direct image",
        fontsize=15,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Selected example id: {example_id}")
    print(f"Histogram subset size: {len(hist_ids)}")
    print(
        "Original vs Direct histogram:"
        f" matched_mean={matched_od.mean():.4f}, matched_std={matched_od.std():.4f},"
        f" nonmatched_mean={nonmatched_od.mean():.4f}, nonmatched_std={nonmatched_od.std():.4f}"
    )
    print(
        "Generated vs Direct histogram:"
        f" matched_mean={matched_gd.mean():.4f}, matched_std={matched_gd.std():.4f},"
        f" nonmatched_mean={nonmatched_gd.mean():.4f}, nonmatched_std={nonmatched_gd.std():.4f}"
    )
    print(f"Saved: {args.out_png}")


if __name__ == "__main__":
    main()
