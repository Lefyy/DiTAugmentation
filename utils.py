from __future__ import annotations


import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


_invalid_filename_chars = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(text: str) -> str:
    text = text.strip().replace("/", "_")
    text = _invalid_filename_chars.sub("_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("._") or "unknown"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


@dataclass
class PredictionInfo:
    class_id: int
    class_name: str
    probability: float


@dataclass
class MetadataRecord:
    dataset: str
    source_index: int
    source_path: str | None
    source_class_id: int
    source_class_name: str
    top3: list[PredictionInfo]
    chosen_class_id: int
    chosen_class_name: str
    chosen_probability: float
    generation_seed: int
    output_path: str
    output_size: int
    native_size: int
    classifier_name: str
    generator_name: str
    timestamp_unix: float