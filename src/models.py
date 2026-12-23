from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel
from transformers.utils import logging as hf_logging

from .config import EncoderConfig

# Убираем лишний служебный шум (полоски загрузки и предупреждения о текстовом конфиге SigLIP)
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
logging.getLogger("transformers").setLevel(logging.ERROR)


def select_device(pref: str = "auto") -> torch.device:
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested in config, but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def open_rgb(image_or_path: Image.Image | str | Path) -> Image.Image:
    if isinstance(image_or_path, Image.Image):
        return ImageOps.exif_transpose(image_or_path).convert("RGB")
    with Image.open(image_or_path) as raw:
        return ImageOps.exif_transpose(raw).convert("RGB")


def center_crop_fraction(img: Image.Image, frac: float = 0.78) -> Image.Image:
    w, h = img.size
    side = max(16, int(min(w, h) * frac))
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def _l2_normalize_vec(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 0 else vec.astype(np.float32)


class ImageEncoder:
    """Wrapper around HuggingFace vision encoders (SigLIP, DINOv2, CLIP)."""

    def __init__(
        self,
        cfg: EncoderConfig,
        device: torch.device,
        use_fp16: bool = True,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.dtype = torch.float16 if (use_fp16 and device.type == "cuda") else torch.float32
        self.model_kind = self._detect_kind(cfg.name, cfg.model_id)

        self.processor = AutoImageProcessor.from_pretrained(cfg.model_id)
        self.model = AutoModel.from_pretrained(
            cfg.model_id,
            dtype=self.dtype if self.device.type == "cuda" else torch.float32,
        )
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _detect_kind(name: str, model_id: str) -> str:
        text = f"{name} {model_id}".lower()
        if "siglip" in text:
            return "siglip"
        if "clip" in text:
            return "clip"
        if "dino" in text:
            return "dino"
        return "generic"

    @torch.inference_mode()
    def _forward_batch(self, images: list[Image.Image]) -> np.ndarray:
        inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=self.device, dtype=self.model.dtype)

        if self.model_kind in ("siglip", "clip") and hasattr(self.model, "get_image_features"):
            feats = self.model.get_image_features(pixel_values=pixel_values)
            if not isinstance(feats, torch.Tensor):
                if hasattr(feats, "pooler_output") and feats.pooler_output is not None:
                    feats = feats.pooler_output
                elif hasattr(feats, "last_hidden_state"):
                    feats = feats.last_hidden_state[:, 0]
        elif self.model_kind == "dino":
            out = self.model(pixel_values=pixel_values)
            # CLS-токен устойчив к яркой инфографике, неоновым рамкам и тексту на карточках WB
            feats = out.last_hidden_state[:, 0].float()
        else:
            out = self.model(pixel_values=pixel_values)
            if getattr(out, "pooler_output", None) is not None:
                feats = out.pooler_output
            else:
                feats = out.last_hidden_state[:, 0]

        feats = F.normalize(feats.float(), dim=-1)
        return feats.cpu().numpy().astype(np.float32)

    def encode_images(self, images: Iterable[Image.Image | str | Path], batch_size: int = 24) -> np.ndarray:
        pil_images = [open_rgb(x) for x in images]
        if not pil_images:
            return np.zeros((0, 1), dtype=np.float32)

        chunks: list[np.ndarray] = []
        for start in range(0, len(pil_images), batch_size):
            batch = pil_images[start : start + batch_size]
            chunks.append(self._forward_batch(batch))
        return np.vstack(chunks)

    def encode_query_views(
        self,
        image: Image.Image | str | Path,
        tta_mode: str = "rot_crop",
        hflip_tta: bool = True,
    ) -> np.ndarray:
        """Возвращает матрицу [num_views, D] L2-нормированных эмбеддингов ракурсов/поворотов запроса."""
        rgb = open_rgb(image)
        if tta_mode == "rot_crop":
            base_views = [
                rgb,
                center_crop_fraction(rgb, 0.78),
                rgb.rotate(90, expand=True),
                rgb.rotate(270, expand=True),
            ]
        elif tta_mode == "rot_hflip":
            base_views = [
                rgb,
                rgb.rotate(90, expand=True),
                rgb.rotate(270, expand=True),
            ]
        else:
            base_views = [rgb]

        all_imgs: list[Image.Image] = []
        for v in base_views:
            all_imgs.append(v)
            if hflip_tta:
                all_imgs.append(ImageOps.mirror(v))

        embs = self._forward_batch(all_imgs)
        step = 2 if hflip_tta else 1
        out_views = []
        for i in range(0, len(all_imgs), step):
            vec = embs[i : i + step].mean(axis=0)
            out_views.append(_l2_normalize_vec(vec))
        return np.vstack(out_views).astype(np.float32)

    def encode_query(self, image: Image.Image | str | Path, hflip_tta: bool = True) -> np.ndarray:
        views = self.encode_query_views(image, tta_mode="hflip", hflip_tta=hflip_tta)
        return views[0]


class EnsembleEncoder:
    """Manages multiple vision encoders configured in config.yaml."""

    def __init__(self, encoder_configs: list[EncoderConfig], device: str = "auto", use_fp16: bool = True) -> None:
        self.device = select_device(device)
        self.encoder_configs = encoder_configs
        self.encoders: dict[str, ImageEncoder] = {}
        for ec in encoder_configs:
            self.encoders[ec.name] = ImageEncoder(ec, device=self.device, use_fp16=use_fp16)

    def encode_images(self, images: list[Image.Image | str | Path], batch_size: int = 24) -> dict[str, np.ndarray]:
        return {
            name: enc.encode_images(images, batch_size=batch_size)
            for name, enc in self.encoders.items()
        }

    def encode_query_views(
        self,
        image: Image.Image | str | Path,
        tta_mode: str = "rot_crop",
        hflip_tta: bool = True,
    ) -> dict[str, np.ndarray]:
        return {
            name: enc.encode_query_views(image, tta_mode=tta_mode, hflip_tta=hflip_tta)
            for name, enc in self.encoders.items()
        }

    def encode_query(self, image: Image.Image | str | Path, hflip_tta: bool = True) -> dict[str, np.ndarray]:
        return {
            name: enc.encode_query(image, hflip_tta=hflip_tta)
            for name, enc in self.encoders.items()
        }
