from __future__ import annotations

from contextlib import contextmanager
from typing import Sequence

import torch
from PIL import Image


DEFAULT_DDPM_CHECKPOINT_URL = (
    "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion.pt"
)


class DDPMGenerator:
    def __init__(
        self,
        checkpoint_url: str,
        device: torch.device,
        num_inference_steps: int = 15,
    ):
        try:
            from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults
        except ImportError as exc:
            raise ImportError(
                "DDPM augmentation requires OpenAI guided-diffusion. "
                "Install it from requirements.txt."
            ) from exc

        self.model_id = checkpoint_url
        self.native_size = 256
        self.device = device
        self.num_inference_steps = num_inference_steps
        self.use_fp16 = self.device.type == "cuda"

        config = model_and_diffusion_defaults()
        config.update(
            attention_resolutions="32,16,8",
            class_cond=True,
            diffusion_steps=1000,
            image_size=256,
            learn_sigma=True,
            noise_schedule="linear",
            num_channels=256,
            num_head_channels=64,
            num_res_blocks=2,
            resblock_updown=True,
            timestep_respacing=f"ddim{num_inference_steps}",
            use_fp16=self.use_fp16,
            use_scale_shift_norm=True,
        )

        self.model, self.diffusion = create_model_and_diffusion(**config)
        state_dict = torch.hub.load_state_dict_from_url(checkpoint_url, map_location="cpu")
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        if self.use_fp16:
            self.model.convert_to_fp16()
        self.model.eval()

    @torch.inference_mode()
    def generate(self, class_ids: Sequence[int], seeds: Sequence[int]) -> list[Image.Image]:
        if len(class_ids) != len(seeds):
            raise ValueError("class_ids and seeds must have the same length")
        if not class_ids:
            return []

        shape = (len(class_ids), 3, self.native_size, self.native_size)
        noise = self._make_seeded_noise(seeds)
        labels = torch.tensor(list(map(int, class_ids)), device=self.device)
        with self._seed_context(int(seeds[0])):
            sample = self.diffusion.ddim_sample_loop(
                self.model,
                shape,
                noise=noise,
                clip_denoised=True,
                model_kwargs={"y": labels},
                device=self.device,
            )
        return [self._tensor_to_image(image) for image in sample]

    def _make_seeded_noise(self, seeds: Sequence[int]) -> torch.Tensor:
        noise_samples = []
        for seed in seeds:
            generator = torch.Generator(device=self.device).manual_seed(int(seed))
            noise_samples.append(
                torch.randn(
                    (1, 3, self.native_size, self.native_size),
                    generator=generator,
                    device=self.device,
                )
            )
        return torch.cat(noise_samples, dim=0)

    def _seed_context(self, seed: int):
        if self.device.type == "cuda":
            devices = [self.device.index] if self.device.index is not None else None
        else:
            devices = []
        return _manual_seed_context(seed, devices)

    def _tensor_to_image(self, image: torch.Tensor) -> Image.Image:
        image = ((image.detach().float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
        image = image.permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(image, mode="RGB")


@contextmanager
def _manual_seed_context(seed: int, devices):
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        yield
