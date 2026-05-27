from __future__ import annotations


from pathlib import Path

import torch

from models.generator import DiTGenerator
from models.classifier import ImageNetClassifier
from augmentation.cli import parse_args
from augmentation.core import process_dataset
from augmentation.dataset_loading import build_dataset
from augmentation.utils import ensure_dir, seed_everything

 
def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device(args.device)

    dataset = build_dataset(args.dataset)
    dataset_name = Path(args.dataset).name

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
        dataset_name=dataset_name,
        dataset=dataset,
        classifier=classifier,
        generator=generator,
        output_root=output_root,
        max_items=args.max_items,
        target_size=args.target_size,
        topk=args.topk,
        classifier_batch_size=args.classifier_batch_size,
        generation_batch_size=args.generation_batch_size,
        skip_existing=args.skip_existing,
        shuffle=args.shuffle,
        base_seed=42,
    )


if __name__ == "__main__":
    main()
