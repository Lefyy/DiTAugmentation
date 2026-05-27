from __future__ import annotations


import dataclasses
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from models.generator import DiTGenerator
from models.classifier import ImageNetClassifier
from augmentation.dataset_loading import get_dataset_sample
from augmentation.utils import MetadataRecord, PredictionInfo, ensure_dir, safe_name


def resize_image(img: Image.Image, size: int) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img.resize((size, size), resample=Image.Resampling.LANCZOS)


def iterate_indices(total_len: int, max_items: int, shuffle: bool, seed: int) -> list[int]:
    indices = list(range(total_len))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(indices)
    return indices[:max_items]


def append_jsonl(path: Path, record: MetadataRecord) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dataclasses.asdict(record), ensure_ascii=False) + "\n")


def process_dataset(
    dataset_name: str,
    dataset,
    classifier: ImageNetClassifier,
    generator: DiTGenerator,
    output_root: Path,
    target_size: int,
    max_items: int,
    topk: int,
    classifier_batch_size: int,
    generation_batch_size: int,
    base_seed: int,
    shuffle: bool,
    skip_existing: bool,
) -> None:
    ensure_dir(output_root)
    metadata_path = output_root / "metadata.jsonl"

    indices = iterate_indices(len(dataset), max_items, shuffle=shuffle, seed=base_seed)
    total = len(indices)

    for start in tqdm(range(0, total, classifier_batch_size), desc=f"Classifying {dataset_name}"):
        batch_indices = indices[start : start + classifier_batch_size]

        pil_images: list[Image.Image] = []
        source_labels: list[int] = []
        source_paths: list[str | None] = []
        for idx in batch_indices:
            img, label, path = get_dataset_sample(dataset, idx)
            pil_images.append(img)
            source_labels.append(label)
            source_paths.append(str(path) if path is not None else None)

        top_ids, top_probs = classifier.predict_topk(pil_images, topk=topk)

        selected_class_ids: list[int] = []
        selected_seeds: list[int] = []
        selected_records: list[MetadataRecord] = []

        for local_i, ds_idx in enumerate(batch_indices):
            ids = top_ids[local_i].numpy().astype(int)
            probs = top_probs[local_i].numpy().astype(float)
            probs = probs / probs.sum()

            rng = np.random.default_rng(base_seed + ds_idx)
            chosen_pos = int(rng.choice(len(ids), p=probs))

            chosen_class_id = int(ids[chosen_pos])
            chosen_probability = float(top_probs[local_i][chosen_pos].item())
            chosen_class_name = classifier.categories[chosen_class_id]

            selected_class_ids.append(chosen_class_id)
            selected_seeds.append(base_seed * 1_000_000 + ds_idx)

            top3: list[PredictionInfo] = []
            for rank in range(len(ids)):
                cid = int(ids[rank])
                top3.append(
                    PredictionInfo(
                        class_id=cid,
                        class_name=classifier.categories[cid],
                        probability=float(top_probs[local_i][rank].item()),
                    )
                )

            source_class_id = source_labels[local_i]
            dataset_classes = getattr(dataset, "classes", None)
            if isinstance(dataset_classes, list) and 0 <= source_class_id < len(dataset_classes):
                source_class_name = dataset_classes[source_class_id]
            else:
                source_class_name = str(source_class_id)

            out_class_dir = output_root / safe_name(str(source_class_name))
            ensure_dir(out_class_dir)
            stem = f"{dataset_name}_{ds_idx:06d}"
            out_img_path = out_class_dir / f"{stem}.png"

            record = MetadataRecord(
                dataset=dataset_name,
                source_index=ds_idx,
                source_path=source_paths[local_i],
                source_class_id=int(source_class_id),
                source_class_name=str(source_class_name),
                top3=top3,
                chosen_class_id=chosen_class_id,
                chosen_class_name=chosen_class_name,
                chosen_probability=chosen_probability,
                generation_seed=base_seed * 1_000_000 + ds_idx,
                output_path=str(out_img_path),
                output_size=target_size,
                native_size=256,
                classifier_name="torchvision/resnet50-IMAGENET1K_V2",
                generator_name=generator.model_id,
                timestamp_unix=time.time(),
            )
            selected_records.append(record)

        for g_start in tqdm(
            range(0, len(selected_class_ids), generation_batch_size),
            desc=f"Generating {dataset_name}",
            leave=False,
        ):
            g_class_ids = selected_class_ids[g_start : g_start + generation_batch_size]
            g_seeds = selected_seeds[g_start : g_start + generation_batch_size]
            g_records = selected_records[g_start : g_start + generation_batch_size]

            generated = generator.generate(g_class_ids, g_seeds)

            print(f"Generated images")

            for img, record in zip(generated, g_records):
                out_path = Path(record.output_path)
                if skip_existing and out_path.exists():
                    continue

                img = resize_image(img, target_size)
                img.save(out_path)

                meta_path = out_path.with_suffix(".json")
                with meta_path.open("w", encoding="utf-8") as f:
                    json.dump(dataclasses.asdict(record), f, ensure_ascii=False, indent=2)

                append_jsonl(metadata_path, record)