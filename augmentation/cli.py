from __future__ import annotations

import argparse

import torch
    

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DiT-based augmentation pipeline")
    p.add_argument("--dataset", required=True, help="Path to an ImageFolder dataset")
    p.add_argument("--output-root", default="./output", help="Output directory")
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