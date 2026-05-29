from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Create output dataset with mixed train and val/test from primary dataset"
    )
    p.add_argument("--primary-dataset-root", required=True, help="Root of primary dataset with train/val/test")
    p.add_argument("--secondary-dataset-root", required=True, help="Root of secondary dataset with class folders")
    p.add_argument("--output-root", required=True, help="Where to write resulting dataset")
    p.add_argument("--train-dir-name", default="train", help="Train directory name in primary dataset")
    p.add_argument("--mix-percent", type=float, required=True, help="Percent of secondary dataset to mix into train")
    p.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    p.add_argument(
        "--copy-mode",
        choices=("skip", "overwrite"),
        default="skip",
        help="How to handle name collisions in target class folders",
    )
    p.add_argument(
    "--append-secondary",
    action="store_true",
    help=(
        "If set, keep 100%% of primary dataset and append mix_percent "
        "from secondary. Otherwise replace part of primary with secondary."
    ),
)
    return p.parse_args()


def copy_primary_dataset(primary_root: Path, output_root: Path, train_dir_name: str) -> tuple[Path, Path]:
    primary_train_root = primary_root / train_dir_name
    if not primary_train_root.exists() or not primary_train_root.is_dir():
        raise FileNotFoundError(f"Train directory not found: {primary_train_root}")

    output_train_root = output_root / train_dir_name
    output_root.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        src = primary_root / split
        if src.exists() and src.is_dir():
            shutil.copytree(src, output_root / split, dirs_exist_ok=True)
    if output_train_root.exists():
        shutil.rmtree(output_train_root)
    output_train_root.mkdir(parents=True, exist_ok=True)

    return primary_train_root, output_train_root


def mix_into_train(
    primary_train_root: Path,
    output_train_root: Path,
    secondary_dataset_root: Path,
    mix_percent: float,
    seed: int,
    copy_mode: str,
    append_secondary: bool,
) -> tuple[int, int, int, int]:
    if not secondary_dataset_root.exists() or not secondary_dataset_root.is_dir():
        raise FileNotFoundError(f"Secondary dataset directory not found: {secondary_dataset_root}")
    if mix_percent < 0 or mix_percent > 100:
        raise ValueError("mix_percent must be in range [0, 100]")

    EXTS = ["*.png", "*.jpg", "*.jpeg"]

    primary_samples: list[tuple[str, Path]] = []
    for class_dir in sorted(p for p in primary_train_root.iterdir() if p.is_dir()):
        for ext in EXTS:
            for img in sorted(class_dir.glob(ext)):
                primary_samples.append((class_dir.name, img))

    secondary_samples: list[tuple[str, Path]] = []
    for class_dir in sorted(p for p in secondary_dataset_root.iterdir() if p.is_dir()):
        for ext in EXTS:
            for img in sorted(class_dir.glob(ext)):
                secondary_samples.append((class_dir.name, img))

    if not primary_samples:
        return 0, 0, 0, 0

    rng = random.Random(seed)
    total_size = len(primary_samples)

    secondary_target = int(total_size * mix_percent / 100.0)
    secondary_target = min(secondary_target, len(secondary_samples))

    if append_secondary:
        primary_target = total_size
    else:
        primary_target = total_size - secondary_target

    selected_primary = (
        rng.sample(primary_samples, primary_target)
        if primary_target < len(primary_samples)
        else list(primary_samples)
    )

    selected_secondary = (
        rng.sample(secondary_samples, secondary_target)
        if secondary_target > 0
        else []
    )

    selected = selected_primary + selected_secondary
    rng.shuffle(selected)
    copied = 0
    skipped = 0

    for class_name, src in selected:
        target_class_dir = output_train_root / class_name
        target_class_dir.mkdir(parents=True, exist_ok=True)
        dst = target_class_dir / src.name
        if dst.exists() and copy_mode == "skip":
            skipped += 1
            continue
        shutil.copy2(src, dst)
        copied += 1

    return copied, skipped, primary_target, secondary_target


def main() -> None:
    args = parse_args()
    primary_train_root, output_train_root = copy_primary_dataset(
        primary_root=Path(args.primary_dataset_root),
        output_root=Path(args.output_root),
        train_dir_name=args.train_dir_name,
    )
    copied, skipped, primary_count, secondary_count = mix_into_train(
        primary_train_root=primary_train_root,
        output_train_root=output_train_root,
        secondary_dataset_root=Path(args.secondary_dataset_root),
        mix_percent=args.mix_percent,
        seed=args.seed,
        copy_mode=args.copy_mode,
        append_secondary=args.append_secondary,
    )
    print(
        f"Done. Copied PNG files: {copied}. Skipped existing files: {skipped}. "
        f"Selected from primary: {primary_count}. Selected from secondary: {secondary_count}."
    )


if __name__ == "__main__":
    main()
