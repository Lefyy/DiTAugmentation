from __future__ import annotations


from pathlib import Path

import torch

from augmentation.models.classifier import ImageNetClassifier
from augmentation.models.factory import build_generator
from augmentation.cli import parse_args
from augmentation.core import process_dataset
from augmentation.dataset_loading import build_dataset
from augmentation.utils import ensure_dir, seed_everything
from experiment_control import ExperimentPaused, PAUSED_EXIT, Runtime

 
def main() -> None:
    args = parse_args()
    runtime = Runtime()
    runtime.check_pause()
    seed_everything(args.seed)

    device = torch.device(args.device)
    runtime.configure(torch, device)

    dataset = build_dataset(args.dataset)
    dataset_name = Path(args.dataset).name

    output_root = Path(args.output_root)
    ensure_dir(output_root)

    classifier = ImageNetClassifier(device=device)
    runtime.check_pause()
    generator = build_generator(args, device)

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
        base_seed=args.seed,
        runtime=runtime,
    )


if __name__ == "__main__":
    try:
        main()
    except ExperimentPaused:
        raise SystemExit(PAUSED_EXIT) from None
