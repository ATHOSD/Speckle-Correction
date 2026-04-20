from __future__ import annotations

import argparse

from data.utils import SPLITS_DIR, build_pairs, make_split_manifest, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a train/val/test split for paired TIFF images.")
    parser.add_argument("--output", type=str, default=str(SPLITS_DIR / "default_split.json"))
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pairs = build_pairs()
    payload = make_split_manifest(
        pairs=pairs,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    write_json(path=args.output, payload=payload)
    print(f"Saved split manifest to {args.output}")
    print(payload["counts"])


if __name__ == "__main__":
    main()
