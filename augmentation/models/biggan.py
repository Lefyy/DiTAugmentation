from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from PIL import Image


class BigGANGenerator:
    def __init__(
        self,
        model_id: str,
        device: torch.device,
        truncation: float = 0.4,
    ):
        try:
            from pytorch_pretrained_biggan import BigGAN
        except ImportError as exc:
            raise ImportError(
                "BigGAN augmentation requires pytorch-pretrained-biggan. "
                "Install it from requirements.txt."
            ) from exc

        self.model_id = model_id
        self.native_size = 256
        self.device = device
        self.truncation = truncation

        self.model = BigGAN.from_pretrained(model_id)
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def generate(self, class_ids: Sequence[int], seeds: Sequence[int]) -> list[Image.Image]:
        if len(class_ids) != len(seeds):
            raise ValueError("class_ids and seeds must have the same length")

        try:
            from pytorch_pretrained_biggan import one_hot_from_int, truncated_noise_sample
        except ImportError as exc:
            raise ImportError(
                "BigGAN augmentation requires pytorch-pretrained-biggan. "
                "Install it from requirements.txt."
            ) from exc

        if not class_ids:
            return []

        noise_vectors = [
            truncated_noise_sample(truncation=self.truncation, batch_size=1, seed=int(seed))[0]
            for seed in seeds
        ]
        noise = torch.from_numpy(np.stack(noise_vectors)).to(self.device)
        class_vector = torch.from_numpy(one_hot_from_int(list(map(int, class_ids)), batch_size=len(class_ids))).to(
            self.device
        )

        output = self.model(noise, class_vector, self.truncation)
        output = ((output.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
        output = output.permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(image, mode="RGB") for image in output]
