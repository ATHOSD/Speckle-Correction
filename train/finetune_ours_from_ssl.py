from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.common import (
    build_dataloader,
    build_model,
    default_device,
    masked_mse_loss,
    save_checkpoint,
    set_full_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finetune ours from a self-supervised pretrained encoder.")
    parser.add_argument("--split-file", type=str, default="artifacts/splits/default_split.json")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/ours_ssl_finetune.pt")
    parser.add_argument("--pretrained-checkpoint", type=str, default="artifacts/checkpoints/ours_ssl_pretrain.pt")
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    parser.add_argument("--encoder-lr-scale", type=float, default=0.1)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=2)
    parser.add_argument("--disable-augmentation", action="store_true")
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def run_epoch(
    model: torch.nn.Module,
    loader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    training: bool,
) -> float:
    model.train(training)
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        inputs = batch["input"].to(device)
        targets = batch["target"].to(device)
        mask = batch["mask"].to(device)

        with torch.set_grad_enabled(training):
            outputs = model(inputs)
            loss = masked_mse_loss(outputs, targets, mask)
            if training and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


def load_pretrained_encoder(model: torch.nn.Module, checkpoint_path: str, device: torch.device) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    encoder_state = checkpoint.get("encoder_state_dict")
    if encoder_state is None:
        raise ValueError("Pretrained checkpoint does not contain 'encoder_state_dict'.")

    model_state = model.state_dict()
    copied = 0
    for key, value in encoder_state.items():
        if key in model_state and model_state[key].shape == value.shape:
            model_state[key] = value
            copied += 1
    model.load_state_dict(model_state, strict=False)
    print(f"Loaded {copied} encoder tensors from {checkpoint_path}")


def main() -> None:
    args = parse_args()
    set_full_seed(args.seed)
    device = default_device(args.device)
    print(f"Using device: {device}")

    train_loader = build_dataloader(
        args.split_file,
        "train",
        args.batch_size,
        shuffle=True,
        augment=not args.disable_augmentation,
        patch_size=args.patch_size,
        random_patch=True,
        num_workers=args.num_workers,
    )
    val_loader = build_dataloader(
        args.split_file,
        "val",
        args.batch_size,
        shuffle=False,
        patch_size=args.patch_size,
        random_patch=False,
        num_workers=args.num_workers,
    )

    model = build_model("ours").to(device)
    load_pretrained_encoder(model, args.pretrained_checkpoint, device)

    encoder_param_names = ("enc1", "enc2", "bottleneck")
    encoder_params = []
    decoder_params = []
    for name, param in model.named_parameters():
        if any(name.startswith(prefix) for prefix in encoder_param_names):
            encoder_params.append(param)
        else:
            decoder_params.append(param)

    optimizer = torch.optim.Adam(
        [
            {"params": encoder_params, "lr": args.lr * args.encoder_lr_scale},
            {"params": decoder_params, "lr": args.lr},
        ]
    )
    print(
        "Finetune lr setup: "
        f"encoder_lr={args.lr * args.encoder_lr_scale}, decoder_lr={args.lr}, "
        f"freeze_encoder_epochs={args.freeze_encoder_epochs}"
    )

    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    checkpoint_path = Path(args.checkpoint)

    for epoch in range(1, args.epochs + 1):
        freeze_encoder = epoch <= args.freeze_encoder_epochs
        for param in encoder_params:
            param.requires_grad = not freeze_encoder
        if freeze_encoder:
            print(f"epoch={epoch} encoder_status=frozen")

        train_loss = run_epoch(model, train_loader, optimizer, device, training=True)
        val_loss = run_epoch(model, val_loader, None, device, training=False)
        print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val_loss - args.early_stop_min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(
                checkpoint_path,
                {
                    "model_name": "ours",
                    "model_state_dict": model.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                    "pretrained_checkpoint": args.pretrained_checkpoint,
                    "input_mode": "original_size",
                },
            )
            print(f"Saved checkpoint to {checkpoint_path}")
        else:
            stale_epochs += 1
            if stale_epochs >= args.early_stop_patience:
                print(
                    "Early stopping triggered "
                    f"(best_epoch={best_epoch}, best_val_loss={best_val_loss:.6f})."
                )
                break


if __name__ == "__main__":
    main()
