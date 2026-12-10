from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create a dataset subset with fixed images per class")
    p.add_argument("--dataset-root", required=True, help="Path to source ImageFolder dataset")
    p.add_argument("--output-root", required=True, help="Where to write subset ImageFolder dataset")
    p.add_argument("--images-per-class", type=int, required=True, help="How many images per class to copy")
    p.add_argument("--train-ratio", type=float, required=True, help="Train split ratio")
    p.add_argument("--test-ratio", type=float, required=True, help="Test split ratio")
    p.add_argument("--val-ratio", type=float, required=True, help="Validation split ratio")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def create_subset(
    dataset_root: Path,
    output_root: Path,
    images_per_class: int,
    train_ratio: float,
    test_ratio: float,
    val_ratio: float,
    seed: int,
) -> None:
    if images_per_class <= 0:
        raise ValueError("images_per_class must be > 0")

    ratio_sum = train_ratio + test_ratio + val_ratio
    if ratio_sum <= 0:
        raise ValueError("Sum of train/test/val ratios must be > 0")

    class_dirs = [p for p in dataset_root.iterdir() if p.is_dir()]
    if not class_dirs:
        raise ValueError(f"No class directories found in {dataset_root}")

    rng = random.Random(seed)
    output_root.mkdir(parents=True, exist_ok=True)

    for class_dir in sorted(class_dirs):
        files = [p for p in class_dir.iterdir() if p.is_file()]
        if len(files) < images_per_class:
            raise ValueError(
                f"Class '{class_dir.name}' has only {len(files)} images, requested {images_per_class}"
            )

        if os.environ.get("DIT_EXPERIMENT_PAUSE"):
            files.sort()
        rng.shuffle(files)
        selected = files[:images_per_class]

        train_count = int(images_per_class * (train_ratio / ratio_sum))
        test_count = int(images_per_class * (test_ratio / ratio_sum))
        val_count = images_per_class - train_count - test_count

        train_files = selected[:train_count]
        test_files = selected[train_count : train_count + test_count]
        val_files = selected[train_count + test_count : train_count + test_count + val_count]

        for split_name, split_files in (("train", train_files), ("test", test_files), ("val", val_files)):
            target_class_dir = output_root / split_name / class_dir.name
            target_class_dir.mkdir(parents=True, exist_ok=True)
            for src in split_files:
                shutil.copy2(src, target_class_dir / src.name)


def main() -> None:
    args = parse_args()
    create_subset(
        dataset_root=Path(args.dataset_root),
        output_root=Path(args.output_root),
        images_per_class=args.images_per_class,
        train_ratio=args.train_ratio,
        test_ratio=args.test_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
