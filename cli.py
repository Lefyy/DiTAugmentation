from __future__ import annotations

import argparse

import torch
    

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DiT-based augmentation pipeline")
    p.add_argument("--dataset", choices=["cifar10", "imagenette"], required=True)
    p.add_argument("--cifar-root", default="./cifar-10-batches-py", help="Where CIFAR-10 will be downloaded")
    p.add_argument("--imagenette-root", default="./imagenette2-160/train/", help="ImageFolder root for Imagenette")
    p.add_argument("--output-root", default="./output", help="Output directory, e.g. cifar10_aug")
    p.add_argument("--max-items", type=int, default=None, help="Override the number of samples to process")
    p.add_argument("--target-size", type=int, default=None, help="Override the final resized square size")
    p.add_argument("--topk", type=int, default=1)
    p.add_argument("--classifier-batch-size", type=int, default=8)
    p.add_argument("--generation-batch-size", type=int, default=1)
    p.add_argument("--num-inference-steps", type=int, default=10)
    p.add_argument("--guidance-scale", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle", action="store_true", help="Shuffle source indices before sampling")
    p.add_argument("--skip-existing", action="store_true", help="Skip images that already exist")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()