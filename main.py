from __future__ import annotations


from pathlib import Path

import torch

from DiT import DiTGenerator
from ResNet import ImageNetClassifier
from cli import parse_args
from core import process_dataset
from dataset_loading import build_dataset
from utils import ensure_dir, seed_everything

 
def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device(args.device)

    dataset = build_dataset(args.dataset, cifar_root=args.cifar_root, imagenette_root=args.imagenette_root)

    default_max_items = 10_000 if args.dataset == "cifar10" else 2_000
    default_target_size = 64 if args.dataset == "cifar10" else 160

    max_items = args.max_items if args.max_items is not None else default_max_items
    target_size = args.target_size if args.target_size is not None else default_target_size

    output_root = Path(args.output_root)
    ensure_dir(output_root)

    classifier = ImageNetClassifier(device=device)
    generator = DiTGenerator(
        model_id="facebook/DiT-XL-2-256",
        device=device,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
    )

    process_dataset(
        dataset_name=args.dataset,
        dataset=dataset,
        classifier=classifier,
        generator=generator,
        output_root=output_root,
        max_items=max_items,
        target_size=target_size,
        topk=args.topk,
        classifier_batch_size=args.classifier_batch_size,
        generation_batch_size=args.generation_batch_size,
        skip_existing=args.skip_existing,
        shuffle=args.shuffle,
        base_seed=42,
    )


if __name__ == "__main__":
    main()
