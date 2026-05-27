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
    return p.parse_args()


def copy_primary_dataset(primary_root: Path, output_root: Path, train_dir_name: str) -> Path:
    train_root = primary_root / train_dir_name
    if not train_root.exists() or not train_root.is_dir():
        raise FileNotFoundError(f"Train directory not found: {train_root}")

    output_root.mkdir(parents=True, exist_ok=True)
    for split in (train_dir_name, "val", "test"):
        src = primary_root / split
        if src.exists() and src.is_dir():
            shutil.copytree(src, output_root / split, dirs_exist_ok=True)

    return output_root / train_dir_name


def mix_into_train(
    train_root: Path,
    secondary_dataset_root: Path,
    mix_percent: float,
    seed: int,
    copy_mode: str,
) -> tuple[int, int, int]:
    if not secondary_dataset_root.exists() or not secondary_dataset_root.is_dir():
        raise FileNotFoundError(f"Secondary dataset directory not found: {secondary_dataset_root}")
    if mix_percent < 0 or mix_percent > 100:
        raise ValueError("mix_percent must be in range [0, 100]")

    class_pngs: dict[str, list[Path]] = {}
    for class_dir in sorted(p for p in secondary_dataset_root.iterdir() if p.is_dir()):
        pngs = sorted(class_dir.glob("*.png"))
        if pngs:
            class_pngs[class_dir.name] = pngs

    if not class_pngs:
        return 0, 0, 0

    min_class_size = min(len(files) for files in class_pngs.values())
    per_class_to_copy = int(min_class_size * mix_percent / 100.0)

    rng = random.Random(seed)
    copied = 0
    skipped = 0

    for class_name, pngs in class_pngs.items():
        target_class_dir = train_root / class_name
        target_class_dir.mkdir(parents=True, exist_ok=True)

        selected = rng.sample(pngs, per_class_to_copy) if per_class_to_copy > 0 else []
        for src in selected:
            dst = target_class_dir / src.name
            if dst.exists() and copy_mode == "skip":
                skipped += 1
                continue
            shutil.copy2(src, dst)
            copied += 1

    return copied, skipped, per_class_to_copy


def main() -> None:
    args = parse_args()
    train_root = copy_primary_dataset(
        primary_root=Path(args.primary_dataset_root),
        output_root=Path(args.output_root),
        train_dir_name=args.train_dir_name,
    )
    copied, skipped, per_class_to_copy = mix_into_train(
        train_root=train_root,
        secondary_dataset_root=Path(args.secondary_dataset_root),
        mix_percent=args.mix_percent,
        seed=args.seed,
        copy_mode=args.copy_mode,
    )
    print(
        f"Done. Copied PNG files: {copied}. Skipped existing files: {skipped}. "
        f"Sampled per class from secondary: {per_class_to_copy}."
    )


if __name__ == "__main__":
    main()
