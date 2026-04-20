from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = PROJECT_ROOT / "train"
EVAL_DIR = PROJECT_ROOT / "evaluation"
DEFAULT_MODELS = [
    "baseline_identity",
    "baseline_gaussian",
    "baseline_cnn",
    "baseline_resnet",
    "baseline_unet",
    "baseline_unet_legacy",
    "ours",
    "ours_ssl",
]
TRAINABLE_MODELS = {"baseline_cnn", "baseline_resnet", "baseline_unet", "baseline_unet_legacy", "ours", "ours_ssl"}
DEFAULT_EPOCHS_BY_MODEL = {
    "baseline_cnn": 30,
    "baseline_resnet": 50,
    "baseline_unet": 50,
    "baseline_unet_legacy": 50,
    "ours": 60,
    "ours_ssl": 60,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate multiple models sequentially using original-size images."
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--model-epochs", nargs="*", default=[])
    parser.add_argument("--default-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--split-file", type=str, default="artifacts/splits/default_split.json")
    parser.add_argument("--force-split", action="store_true")
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--skip-summary", action="store_true")
    return parser.parse_args()


def parse_epoch_overrides(items: list[str]) -> dict[str, int]:
    overrides: dict[str, int] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --model-epochs entry '{item}'. Expected model_name=epochs.")
        model_name, epoch_text = item.split("=", 1)
        overrides[model_name.strip()] = int(epoch_text)
    return overrides


def run_command(command: list[str]) -> None:
    print(f"\n[run] {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def ensure_split_file(python_bin: str, split_file: str, force_split: bool) -> None:
    split_path = PROJECT_ROOT / split_file
    if split_path.exists() and not force_split:
        return
    run_command([python_bin, "-m", "data.split_dataset", "--output", split_file])


def main() -> None:
    args = parse_args()
    epoch_overrides = parse_epoch_overrides(args.model_epochs)

    ensure_split_file(args.python, args.split_file, args.force_split)

    for model_name in args.models:
        epochs = epoch_overrides.get(model_name, args.default_epochs or DEFAULT_EPOCHS_BY_MODEL.get(model_name, 1))
        checkpoint = f"artifacts/checkpoints/{model_name}.pt"
        output = f"artifacts/results/{model_name}_test.json"

        if model_name == "ours_ssl":
            train_command = [
                args.python,
                str(TRAIN_DIR / "finetune_ours_from_ssl.py"),
                "--split-file",
                args.split_file,
                "--batch-size",
                str(args.batch_size),
                "--patch-size",
                str(args.patch_size),
                "--num-workers",
                str(args.num_workers),
                "--seed",
                str(args.seed),
                "--device",
                args.device,
                "--checkpoint",
                checkpoint,
                "--epochs",
                str(epochs),
                "--lr",
                str(args.lr),
                "--early-stop-patience",
                str(args.early_stop_patience),
                "--early-stop-min-delta",
                str(args.early_stop_min_delta),
            ]
        else:
            train_command = [
                args.python,
                str(TRAIN_DIR / "supervised.py"),
                "--model",
                model_name,
                "--split-file",
                args.split_file,
                "--batch-size",
                str(args.batch_size),
                "--patch-size",
                str(args.patch_size),
                "--num-workers",
                str(args.num_workers),
                "--seed",
                str(args.seed),
                "--device",
                args.device,
                "--checkpoint",
                checkpoint,
            ]
            if model_name in TRAINABLE_MODELS:
                train_command.extend(
                    [
                        "--epochs",
                        str(epochs),
                        "--lr",
                        str(args.lr),
                        "--early-stop-patience",
                        str(args.early_stop_patience),
                        "--early-stop-min-delta",
                        str(args.early_stop_min_delta),
                    ]
                )

        eval_command = [
            args.python,
            str(EVAL_DIR / "test_model.py"),
            "--model",
            "ours" if model_name == "ours_ssl" else model_name,
            "--split-file",
            args.split_file,
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--device",
            args.device,
            "--checkpoint",
            checkpoint,
            "--output",
            output,
        ]

        run_command(train_command)
        run_command(eval_command)

    if not args.skip_summary:
        run_command([args.python, str(EVAL_DIR / "summarize_results.py"), "--models", *args.models])


if __name__ == "__main__":
    main()
