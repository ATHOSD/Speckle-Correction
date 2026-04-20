from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = PROJECT_ROOT / "run"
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


SCRIPT_MAP = {
    "baseline_identity": {
        "train": RUN_DIR / "train_baseline_identity.py",
        "test": RUN_DIR / "test_baseline_identity.py",
    },
    "baseline_gaussian": {
        "train": RUN_DIR / "train_baseline_gaussian.py",
        "test": RUN_DIR / "test_baseline_gaussian.py",
    },
    "baseline_cnn": {
        "train": RUN_DIR / "train_baseline_cnn.py",
        "test": RUN_DIR / "test_baseline_cnn.py",
    },
    "baseline_resnet": {
        "train": RUN_DIR / "train_baseline_resnet.py",
        "test": RUN_DIR / "test_baseline_resnet.py",
    },
    "baseline_unet": {
        "train": RUN_DIR / "train_baseline_unet.py",
        "test": RUN_DIR / "test_baseline_unet.py",
    },
    "baseline_unet_legacy": {
        "train": RUN_DIR / "train_baseline_unet_legacy.py",
        "test": RUN_DIR / "test_baseline_unet_legacy.py",
    },
    "ours": {
        "train": RUN_DIR / "train_ours.py",
        "test": RUN_DIR / "test_ours.py",
    },
    "ours_ssl": {
        "train": RUN_DIR / "finetune_ours_from_ssl.py",
        "test": RUN_DIR / "test_ours.py",
    },
}
SUMMARY_SCRIPT = RUN_DIR / "summarize_results.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and test multiple models sequentially with per-model epoch control."
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Models to run in order.")
    parser.add_argument(
        "--model-epochs",
        nargs="*",
        default=[],
        help="Per-model epoch overrides in the form model_name=epochs.",
    )
    parser.add_argument("--default-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--split-file", type=str, default="artifacts/splits/default_split.json")
    parser.add_argument("--force-split", action="store_true", help="Regenerate the split file before running.")
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python interpreter used to launch the train/test scripts.",
    )
    parser.add_argument("--skip-summary", action="store_true", help="Skip automatic summary-table generation.")
    return parser.parse_args()


def parse_epoch_overrides(items: list[str]) -> dict[str, int]:
    overrides: dict[str, int] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --model-epochs entry '{item}'. Expected model_name=epochs.")
        model_name, epoch_text = item.split("=", 1)
        model_name = model_name.strip()
        if model_name not in SCRIPT_MAP:
            raise ValueError(f"Unknown model '{model_name}' in --model-epochs.")
        try:
            overrides[model_name] = int(epoch_text)
        except ValueError as exc:
            raise ValueError(f"Invalid epoch value in '{item}'.") from exc
    return overrides


def validate_models(models: list[str]) -> None:
    for model_name in models:
        if model_name not in SCRIPT_MAP:
            raise ValueError(
                f"Unknown model '{model_name}'. Supported models: {', '.join(sorted(SCRIPT_MAP))}."
            )


def run_command(command: list[str]) -> None:
    print(f"\n[run] {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def ensure_split_file(python_bin: str, split_file: str, force_split: bool) -> None:
    split_path = PROJECT_ROOT / split_file
    if split_path.exists() and not force_split:
        return
    command = [
        python_bin,
        "-m",
        "data.split_dataset",
        "--output",
        split_file,
    ]
    run_command(command)


def build_train_command(
    python_bin: str,
    model_name: str,
    split_file: str,
    batch_size: int,
    image_size: int,
    seed: int,
    device: str,
    lr: float,
    epochs: int,
    early_stop_patience: int,
    early_stop_min_delta: float,
) -> list[str]:
    checkpoint = f"artifacts/checkpoints/{model_name}.pt"
    command = [
        python_bin,
        str(SCRIPT_MAP[model_name]["train"]),
        "--split-file",
        split_file,
        "--batch-size",
        str(batch_size),
        "--image-size",
        str(image_size),
        "--seed",
        str(seed),
        "--device",
        device,
        "--checkpoint",
        checkpoint,
    ]
    if model_name == "ours_ssl":
        command.extend(
            [
                "--pretrained-checkpoint",
                "artifacts/checkpoints/ours_ssl_pretrain.pt",
            ]
        )
    if model_name in TRAINABLE_MODELS:
        command.extend(
            [
                "--epochs",
                str(epochs),
                "--lr",
                str(lr),
                "--early-stop-patience",
                str(early_stop_patience),
                "--early-stop-min-delta",
                str(early_stop_min_delta),
            ]
        )
    return command


def build_test_command(
    python_bin: str,
    model_name: str,
    split_file: str,
    batch_size: int,
    image_size: int,
    device: str,
) -> list[str]:
    checkpoint = f"artifacts/checkpoints/{model_name}.pt"
    output = f"artifacts/results/{model_name}_test.json"
    return [
        python_bin,
        str(SCRIPT_MAP[model_name]["test"]),
        "--split-file",
        split_file,
        "--batch-size",
        str(batch_size),
        "--image-size",
        str(image_size),
        "--device",
        device,
        "--checkpoint",
        checkpoint,
        "--output",
        output,
    ]


def main() -> None:
    args = parse_args()
    validate_models(args.models)
    epoch_overrides = parse_epoch_overrides(args.model_epochs)

    print(f"Python interpreter: {args.python}", flush=True)
    print(f"Requested device: {args.device}", flush=True)
    print(f"Models to run: {', '.join(args.models)}", flush=True)

    ensure_split_file(args.python, args.split_file, args.force_split)

    for model_name in args.models:
        default_epochs = DEFAULT_EPOCHS_BY_MODEL.get(model_name)
        epochs = epoch_overrides.get(model_name, args.default_epochs or default_epochs)
        print(f"\n=== {model_name} ===", flush=True)
        if model_name in TRAINABLE_MODELS:
            print(f"epochs={epochs}", flush=True)
            print(
                "early_stop="
                f"patience:{args.early_stop_patience},min_delta:{args.early_stop_min_delta}",
                flush=True,
            )
        else:
            print("epochs=not_applicable", flush=True)

        train_command = build_train_command(
            python_bin=args.python,
            model_name=model_name,
            split_file=args.split_file,
            batch_size=args.batch_size,
            image_size=args.image_size,
            seed=args.seed,
            device=args.device,
            lr=args.lr,
            epochs=epochs,
            early_stop_patience=args.early_stop_patience,
            early_stop_min_delta=args.early_stop_min_delta,
        )
        test_command = build_test_command(
            python_bin=args.python,
            model_name=model_name,
            split_file=args.split_file,
            batch_size=args.batch_size,
            image_size=args.image_size,
            device=args.device,
        )
        run_command(train_command)
        run_command(test_command)

    if not args.skip_summary:
        summary_command = [
            args.python,
            str(SUMMARY_SCRIPT),
            "--models",
            *args.models,
        ]
        run_command(summary_command)

    print("\nAll requested models finished successfully.", flush=True)


if __name__ == "__main__":
    main()
