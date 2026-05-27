from __future__ import annotations


from typing import Sequence

import torch
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50


class ImageNetClassifier:
    def __init__(self, device: torch.device):
        self.device = device
        self.weights = ResNet50_Weights.IMAGENET1K_V2
        self.categories = list(self.weights.meta["categories"])
        self.preprocess = self.weights.transforms()

        self.model = resnet50(weights=self.weights)
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def predict_topk(self, pil_images: Sequence[Image.Image], topk: int = 3):
        batch = torch.stack([self.preprocess(img.convert("RGB")) for img in pil_images]).to(self.device)
        logits = self.model(batch)
        probs = torch.softmax(logits, dim=-1)
        top_probs, top_ids = probs.topk(topk, dim=-1)
        return top_ids.cpu(), top_probs.cpu()