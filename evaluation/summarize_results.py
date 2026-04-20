from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "artifacts" / "results"
DEFAULT_MARKDOWN_OUTPUT = DEFAULT_RESULTS_DIR / "summary_table.md"
DEFAULT_CSV_OUTPUT = DEFAULT_RESULTS_DIR / "summary_table.csv"
DEFAULT_MODELS = [
    "baseline_identity",
    "baseline_gaussian",
    "baseline_cnn",
    "baseline_resnet",
    "baseline_unet",
    "ours",
    "baseline_unet_legacy",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize test JSON results into Markdown and CSV tables.")
    parser.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--markdown-output", type=str, default=str(DEFAULT_MARKDOWN_OUTPUT))
    parser.add_argument("--csv-output", type=str, default=str(DEFAULT_CSV_OUTPUT))
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    return parser.parse_args()


def load_result(path: Path) -> dict[str, float] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def extract_generated_metrics(payload: dict[str, object] | None) -> dict[str, object] | None:
    if payload is None:
        return None
    generated = payload.get("generated_vs_direct")
    if isinstance(generated, dict):
        return generated
    return payload


def format_metric(value: float | int | None, precision: int = 6) -> str:
    if value is None:
        return "NA"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{precision}f}"


FIELDS = ["model", "num_samples", "mse", "pcc", "psnr", "ssim",
          "delta_mse", "delta_pcc", "delta_psnr", "delta_ssim"]


def build_rows(results_dir: Path, models: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for model_name in models:
        payload = load_result(results_dir / f"{model_name}_test.json")
        row = {f: "NA" for f in FIELDS}
        row["model"] = model_name
        selected = extract_generated_metrics(payload)
        if selected is not None:
            row["num_samples"] = format_metric(selected.get("num_samples"))
            row["mse"]  = format_metric(selected.get("mse"))
            row["pcc"]  = format_metric(selected.get("pcc"))
            row["psnr"] = format_metric(selected.get("psnr"))
            row["ssim"] = format_metric(selected.get("ssim"))
        if payload is not None:
            imp = payload.get("improvement_over_diffraction", {})
            if isinstance(imp, dict):
                row["delta_mse"]  = format_metric(imp.get("delta_mse"))
                row["delta_pcc"]  = format_metric(imp.get("delta_pcc"))
                row["delta_psnr"] = format_metric(imp.get("delta_psnr"))
                row["delta_ssim"] = format_metric(imp.get("delta_ssim"))
        rows.append(row)
    return rows


def write_markdown(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "| model | num_samples | mse | pcc | psnr | ssim | Δmse | Δpcc | Δpsnr | Δssim |"
    sep    = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, sep]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['num_samples']} "
            f"| {row['mse']} | {row['pcc']} | {row['psnr']} | {row['ssim']} "
            f"| {row['delta_mse']} | {row['delta_pcc']} | {row['delta_psnr']} | {row['delta_ssim']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    markdown_output = Path(args.markdown_output)
    csv_output = Path(args.csv_output)

    rows = build_rows(results_dir, args.models)
    write_markdown(markdown_output, rows)
    write_csv(csv_output, rows)

    print(f"Saved Markdown summary to {markdown_output}")
    print(f"Saved CSV summary to {csv_output}")
    print(markdown_output.read_text(encoding='utf-8'))


if __name__ == "__main__":
    main()
