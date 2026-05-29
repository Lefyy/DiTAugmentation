from __future__ import annotations

import argparse

import torch


def build_generator(args: argparse.Namespace, device: torch.device):
    if args.generator == "dit":
        from augmentation.models.generator import DiTGenerator

        return DiTGenerator(
            model_id="facebook/DiT-XL-2-256",
            device=device,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
        )
    if args.generator == "biggan":
        from augmentation.models.biggan import BigGANGenerator

        return BigGANGenerator(
            model_id=args.biggan_model,
            device=device,
            truncation=args.biggan_truncation,
        )
    if args.generator == "ddpm":
        from augmentation.models.ddpm import DDPMGenerator

        return DDPMGenerator(
            checkpoint_url=args.ddpm_checkpoint_url,
            device=device,
            num_inference_steps=args.num_inference_steps,
        )
    raise ValueError(f"Unsupported generator: {args.generator}")
