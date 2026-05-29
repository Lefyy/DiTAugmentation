from __future__ import annotations

import argparse

import torch

DEFAULT_DDPM_CHECKPOINT_URL = (
    "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion.pt"
)
    

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DiT-based augmentation pipeline")
    p.add_argument("--dataset", required=True, help="Path to an ImageFolder dataset")
    p.add_argument("--output-root", default="./output", help="Output directory")
    p.add_argument(
        "--generator",
        choices=("dit", "biggan", "ddpm"),
        default="dit",
        help="Generator backend to use",
    )
    p.add_argument("--biggan-model", default="biggan-deep-256", help="pytorch-pretrained-biggan model name")
    p.add_argument("--biggan-truncation", type=float, default=0.4, help="BigGAN truncation value")
    p.add_argument(
        "--ddpm-checkpoint-url",
        default=DEFAULT_DDPM_CHECKPOINT_URL,
        help="OpenAI guided-diffusion ImageNet 256 checkpoint URL",
    )
    p.add_argument("--max-items", type=int, default=10_000, help="Number of samples to process")
    p.add_argument("--target-size", type=int, default=160, help="Final resized square size")
    p.add_argument("--topk", type=int, default=1)
    p.add_argument("--classifier-batch-size", type=int, default=32)
    p.add_argument("--generation-batch-size", type=int, default=8)
    p.add_argument("--num-inference-steps", type=int, default=15)
    p.add_argument("--guidance-scale", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle", action="store_true", help="Shuffle source indices before sampling")
    p.add_argument("--skip-existing", action="store_true", help="Skip images that already exist")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()
