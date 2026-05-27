from __future__ import annotations


from pathlib import Path

from PIL import Image
from torchvision import transforms
from torchvision.datasets import ImageFolder


def build_dataset(dataset: str):
    root = Path(dataset)
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset root does not exist: {root}. It should be an ImageFolder-style directory."
        )
    return ImageFolder(root=root)


def get_dataset_sample(dataset, index: int):
    item = dataset[index]
    if not isinstance(item, tuple) or len(item) < 2:
        raise ValueError("Unexpected dataset item format")

    image, label = item[0], item[1]
    path = None

    if hasattr(dataset, "samples") and index < len(dataset.samples):
        try:
            path = dataset.samples[index][0]
        except Exception:
            path = None

    if not isinstance(image, Image.Image):
        image = transforms.functional.to_pil_image(image)

    return image, int(label), path