from __future__ import annotations


from pathlib import Path

from PIL import Image
from torchvision import datasets, transforms
from torchvision.datasets import ImageFolder


def build_dataset(dataset: str, cifar_root: str, imagenette_root: str):
    dataset = dataset.lower().strip()
    if dataset == "cifar10":
        return datasets.CIFAR10(root=cifar_root, train=True, download=True)
    if dataset == "imagenette":
        root = Path(imagenette_root)
        if not root.exists():
            raise FileNotFoundError(
                f"Imagenette root does not exist: {root}. It should be an ImageFolder-style directory."
            )
        return ImageFolder(root=root)
    raise ValueError("Unsupported dataset. Use 'cifar10' or 'imagenette'.")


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