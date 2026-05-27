from __future__ import annotations

import subprocess
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT_DIR)


def run_for_dataset(source_dataset: str, prefix: str) -> None:
    subset_root = ROOT_DIR / f"{prefix}-500-subset"
    dit_root = ROOT_DIR / f"{prefix}-500-subset-dit"

    run(
        [
            "python",
            "subset_dataset.py",
            "--dataset-root",
            str(ROOT_DIR / source_dataset),
            "--output-root",
            str(subset_root),
            "--images-per-class",
            "500",
            "--train-ratio",
            "0.7",
            "--test-ratio",
            "0.15",
            "--val-ratio",
            "0.15",
        ]
    )

    run(
        [
            "python",
            "train.py",
            "--dataset-root",
            str(subset_root),
            "--results-dir",
            str(ROOT_DIR / f"baseline-{prefix}-500-subset"),
        ]
    )

    run(
        [
            "python",
            "augmentation/main.py",
            "--dataset",
            str(subset_root / "train"),
            "--output-root",
            str(dit_root),
        ]
    )

    for mix_percent in (100, 50, 25):
        mixed_root = ROOT_DIR / f"{prefix}-500-{mix_percent}-dit"
        run(
            [
                "python",
                "mix_datasets.py",
                "--primary-dataset-root",
                str(subset_root),
                "--secondary-dataset-root",
                str(dit_root),
                "--output-root",
                str(mixed_root),
                "--mix-percent",
                str(mix_percent),
            ]
        )
        run(
            [
                "python",
                "train.py",
                "--dataset-root",
                str(mixed_root),
                "--results-dir",
                str(ROOT_DIR / f"baseline-{prefix}-500-{mix_percent}-dit"),
            ]
        )

    run(
        [
            "python",
            "train.py",
            "--dataset-root",
            str(subset_root),
            "--results-dir",
            str(ROOT_DIR / f"baseline-{prefix}-500-subset-randaugment"),
            "--randaugment",
        ]
    )

    run(
        [
            "python",
            "train.py",
            "--dataset-root",
            str(subset_root),
            "--results-dir",
            str(ROOT_DIR / f"baseline-{prefix}-500-subset-cutmix"),
            "--cutmix-alpha",
            "0.2",
        ]
    )

    run(
        [
            "python",
            "train.py",
            "--dataset-root",
            str(subset_root),
            "--results-dir",
            str(ROOT_DIR / f"baseline-{prefix}-500-subset-mixup"),
            "--mixup-alpha",
            "0.2",
        ]
    )


def main() -> None:
    run_for_dataset("imagenette2-160", "imagenette")
    run_for_dataset("imagewoof2-160", "imagewoof")


if __name__ == "__main__":
    main()
