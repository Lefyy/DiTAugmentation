from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
PYTHON = sys.executable


def run(cmd: list[str]) -> None:
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT_DIR)


def run_for_dataset(source_dataset: str, prefix: str) -> None:
    subset_root = ROOT_DIR / f"{prefix}-500-subset"
    augmentation_methods = {
        #"dit": "dit",
        "gan": "biggan",
        "ddpm": "ddpm",
    }

    run(
        [
            PYTHON,
            "subset_dataset.py",
            "--dataset-root",
            str(ROOT_DIR / source_dataset / "train"),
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

    # run(
    #     [
    #         "python",
    #         "train.py",
    #         "--dataset-root",
    #         str(subset_root),
    #         "--results-dir",
    #         str(ROOT_DIR / f"baseline-{prefix}-500-subset"),
    #     ]
    # )

    for method_name, generator_name in augmentation_methods.items():
        augmented_root = ROOT_DIR / f"{prefix}-500-subset-{method_name}"
        run(
            [
            PYTHON,
                "-m",
                "augmentation.main",
                "--dataset",
                str(subset_root / "train"),
                "--output-root",
                str(augmented_root),
                "--generator",
                generator_name,
            ]
        )

    #     for mix_percent in (100, 50, 25):
    #         mixed_root = ROOT_DIR / f"{prefix}-500-{mix_percent}-{method_name}"
    #         run(
    #             [
    #                 "python",
    #                 "mix_datasets.py",
    #                 "--primary-dataset-root",
    #                 str(subset_root),
    #                 "--secondary-dataset-root",
    #                 str(augmented_root),
    #                 "--output-root",
    #                 str(mixed_root),
    #                 "--mix-percent",
    #                 str(mix_percent),
    #             ]
    #         )
    #         run(
    #             [
    #                 "python",
    #                 "train.py",
    #                 "--dataset-root",
    #                 str(mixed_root),
    #                 "--results-dir",
    #                 str(ROOT_DIR / f"baseline-{prefix}-500-{mix_percent}-{method_name}"),
    #             ]
    #         )

    #         appended_root = ROOT_DIR / f"{prefix}-500-{mix_percent}-{method_name}-append"
    #         run(
    #             [
    #                 "python",
    #                 "mix_datasets.py",
    #                 "--primary-dataset-root",
    #                 str(subset_root),
    #                 "--secondary-dataset-root",
    #                 str(augmented_root),
    #                 "--output-root",
    #                 str(appended_root),
    #                 "--mix-percent",
    #                 str(mix_percent),
    #                 "--append-secondary",
    #             ]
    #         )
    #         run(
    #             [
    #                 "python",
    #                 "train.py",
    #                 "--dataset-root",
    #                 str(appended_root),
    #                 "--results-dir",
    #                 str(ROOT_DIR / f"baseline-{prefix}-500-{mix_percent}-{method_name}-append"),
    #             ]
    #         )

    # run(
    #     [
    #         "python",
    #         "train.py",
    #         "--dataset-root",
    #         str(subset_root),
    #         "--results-dir",
    #         str(ROOT_DIR / f"baseline-{prefix}-500-subset-randaugment"),
    #         "--randaugment",
    #     ]
    # )

    # run(
    #     [
    #         "python",
    #         "train.py",
    #         "--dataset-root",
    #         str(subset_root),
    #         "--results-dir",
    #         str(ROOT_DIR / f"baseline-{prefix}-500-subset-cutmix"),
    #         "--cutmix-alpha",
    #         "0.2",
    #     ]
    # )

    # run(
    #     [
    #         "python",
    #         "train.py",
    #         "--dataset-root",
    #         str(subset_root),
    #         "--results-dir",
    #         str(ROOT_DIR / f"baseline-{prefix}-500-subset-mixup"),
    #         "--mixup-alpha",
    #         "0.2",
    #     ]
    # )


def main() -> None:
    run_for_dataset("imagenette2-160", "imagenette")
    # run_for_dataset("imagewoof2-160", "imagewoof")


if __name__ == "__main__":
    main()
