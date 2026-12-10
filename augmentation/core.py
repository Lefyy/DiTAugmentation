from __future__ import annotations


import dataclasses
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from augmentation.models.classifier import ImageNetClassifier
from augmentation.dataset_loading import get_dataset_sample
from augmentation.utils import MetadataRecord, PredictionInfo, ensure_dir, safe_name
from experiment_control import Runtime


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
    generator,
    output_root: Path,
    target_size: int,
    max_items: int,
    topk: int,
    classifier_batch_size: int,
    generation_batch_size: int,
    base_seed: int,
    shuffle: bool,
    skip_existing: bool,
    runtime: Runtime | None = None,
) -> None:
    runtime = runtime or Runtime()
    ensure_dir(output_root)
    metadata_path = output_root / "metadata.jsonl"

    indices = iterate_indices(len(dataset), max_items, shuffle=shuffle, seed=base_seed)
    total = len(indices)
    expected_metadata: list[Path] = []

    def output_path(index: int, label: int) -> Path:
        name = dataset.classes[label]
        return output_root / safe_name(name) / f"{dataset_name}_{index:06d}.png"

    for start in tqdm(range(0, total, classifier_batch_size), desc=f"Classifying {dataset_name}"):
        runtime.check_pause()
        batch_indices = indices[start : start + classifier_batch_size]
        if runtime.managed:
            pending = []
            for index in batch_indices:
                path = output_path(index, dataset.samples[index][1])
                metadata = path.with_suffix(".json")
                expected_metadata.append(metadata)
                if not skip_existing or not (path.is_file() and metadata.is_file()):
                    pending.append(index)
            batch_indices = pending
            if not batch_indices:
                continue

        pil_images: list[Image.Image] = []
        source_labels: list[int] = []
        source_paths: list[str | None] = []
        for idx in batch_indices:
            img, label, path = get_dataset_sample(dataset, idx)
            pil_images.append(img)
            source_labels.append(label)
            source_paths.append(str(path) if path is not None else None)

        started = time.monotonic()
        top_ids, top_probs = classifier.predict_topk(pil_images, topk=topk)
        runtime.yield_gpu(started)
        runtime.check_pause()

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
                native_size=getattr(generator, "native_size", 256),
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
            runtime.check_pause()
            g_class_ids = selected_class_ids[g_start : g_start + generation_batch_size]
            g_seeds = selected_seeds[g_start : g_start + generation_batch_size]
            g_records = selected_records[g_start : g_start + generation_batch_size]

            started = time.monotonic()
            generated = generator.generate(g_class_ids, g_seeds)
            if len(generated) != len(g_records):
                raise RuntimeError(f"Expected {len(g_records)} generated images, got {len(generated)}")
            runtime.yield_gpu(started)

            for img, record in zip(generated, g_records):
                out_path = Path(record.output_path)
                if skip_existing and not runtime.managed and out_path.exists():
                    continue

                img = resize_image(img, target_size)
                meta_path = out_path.with_suffix(".json")
                if runtime.managed:
                    image_temp = out_path.with_suffix(".png.tmp")
                    meta_temp = meta_path.with_suffix(".json.tmp")
                    img.save(image_temp, format="PNG")
                    meta_temp.write_text(
                        json.dumps(dataclasses.asdict(record), ensure_ascii=False, indent=2), encoding="utf-8",
                    )
                    image_temp.replace(out_path)
                    meta_temp.replace(meta_path)
                else:
                    img.save(out_path)
                    with meta_path.open("w", encoding="utf-8") as f:
                        json.dump(dataclasses.asdict(record), f, ensure_ascii=False, indent=2)
                    append_jsonl(metadata_path, record)
            runtime.check_pause()

    if runtime.managed:
        manifest_temp = metadata_path.with_suffix(".jsonl.tmp")
        with manifest_temp.open("w", encoding="utf-8") as manifest:
            for meta_path in expected_metadata:
                runtime.check_pause()
                record = json.loads(meta_path.read_text(encoding="utf-8"))
                manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
        manifest_temp.replace(metadata_path)
