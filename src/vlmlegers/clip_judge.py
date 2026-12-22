"""CLIP ViT-B/32 entraîné sur LAION-400M (OpenCLIP) utilisé comme juge image-texte."""
from __future__ import annotations

import open_clip
import torch
import torch.nn.functional as F

from .quantize import apply_precision, split_attention


class ClipMatcher:
    name = "clip"

    def __init__(self, weights, precision="fp32", device="cpu"):
        self.device = device
        model, _, self.transform = open_clip.create_model_and_transforms(
            "ViT-B-32-quickgelu", pretrained=str(weights))
        split_attention(model.eval().requires_grad_(False).float())
        self.model = apply_precision(model, precision).to(device)
        self.tok = open_clip.get_tokenizer("ViT-B-32-quickgelu")

    @torch.inference_mode()
    def encode_images(self, images):
        x = torch.stack([self.transform(i) for i in images]).to(self.device)
        return F.normalize(self.model.encode_image(x).float(), dim=-1).cpu()

    @torch.inference_mode()
    def encode_texts(self, texts, batch=256):
        out = [self.model.encode_text(self.tok(texts[i:i + batch]).to(self.device)).float().cpu()
               for i in range(0, len(texts), batch)]
        return F.normalize(torch.cat(out), dim=-1)
