from __future__ import annotations


from typing import Sequence

import torch
from PIL import Image

from diffusers import DiTPipeline, DPMSolverMultistepScheduler


class DiTGenerator:
    def __init__(
        self,
        model_id: str,
        device: torch.device,
        num_inference_steps: int = 10,
        guidance_scale: float = 4.0,
    ):
        self.model_id = model_id
        self.native_size = 256
        self.device = device
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale

        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.pipe = DiTPipeline.from_pretrained(model_id, torch_dtype=dtype)
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe = self.pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

    @torch.inference_mode()
    def generate(self, class_ids: Sequence[int], seeds: Sequence[int]) -> list[Image.Image]:
        if len(class_ids) != len(seeds):
            raise ValueError("class_ids and seeds must have the same length")

        generators = [torch.Generator(device=self.device).manual_seed(int(seed)) for seed in seeds]
        output = self.pipe(
            class_labels=list(map(int, class_ids)),
            generator=generators,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            output_type="pil",
            return_dict=True,
        )
        return list(output.images)
