"""Локальное выделение объекта (вырезание фона) через кэшированный briaai/RMBG-1.4 на PyTorch."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps
from safetensors.torch import load_file


def _load_bria_rmbg_class(snap: Path):
    pkg_name = "_bria_rmbg_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(snap)]
        sys.modules[pkg_name] = pkg

        for mod_name in ("MyConfig", "briarmbg"):
            full_name = f"{pkg_name}.{mod_name}"
            spec = importlib.util.spec_from_file_location(full_name, snap / f"{mod_name}.py")
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full_name] = mod
            spec.loader.exec_module(mod)
    return sys.modules[f"{pkg_name}.briarmbg"].BriaRMBG


class ForegroundExtractor:
    """Вырезает основной объект на изображении и размещает на нейтральном квадратном фоне."""

    def __init__(
        self,
        model_id: str = "briaai/RMBG-1.4",
        device: str = "auto",
        bg_rgb: tuple[int, int, int] = (240, 240, 240),
        crop_pad: float = 0.08,
    ) -> None:
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.bg_rgb = bg_rgb
        self.crop_pad = crop_pad

        snap = Path(snapshot_download(model_id, local_files_only=True))
        bria_cls = _load_bria_rmbg_class(snap)
        self.model = bria_cls()
        safetensors_path = snap / "model.safetensors"
        if safetensors_path.exists():
            state = load_file(str(safetensors_path))
        else:
            state = torch.load(str(snap / "pytorch_model.bin"), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict_mask(self, rgb: Image.Image) -> np.ndarray:
        w, h = rgb.size
        resized = rgb.resize((1024, 1024), Image.Resampling.BILINEAR)
        tensor = TF.normalize(TF.to_tensor(resized), [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]).unsqueeze(0).to(self.device)
        pred = self.model(tensor)[0][0]
        if pred.ndim == 3:
            pred = pred.unsqueeze(0)
        mask = TF.resize(pred, (h, w)).squeeze().float().cpu().numpy()
        mn, mx = float(mask.min()), float(mask.max())
        if mx - mn > 1e-6:
            mask = (mask - mn) / (mx - mn)
        else:
            mask = np.zeros((h, w), dtype=np.float32)
        return np.clip(mask, 0.0, 1.0)

    def extract(self, image_or_path: Image.Image | str | Path) -> tuple[Image.Image, float, bool]:
        """Возвращает (cutout_rgb, fg_ratio, was_cut)."""
        if isinstance(image_or_path, Image.Image):
            rgb = ImageOps.exif_transpose(image_or_path).convert("RGB")
        else:
            with Image.open(image_or_path) as raw:
                rgb = ImageOps.exif_transpose(raw).convert("RGB")

        mask = self.predict_mask(rgb)
        alpha = (mask * 255.0).astype(np.uint8)
        fg_ratio = float((alpha > 128).mean())
        if fg_ratio < 0.03 or fg_ratio > 0.96:
            return rgb, fg_ratio, False

        ys, xs = np.where(alpha > 96)
        if len(xs) == 0:
            return rgb, fg_ratio, False

        h, w = alpha.shape
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        py = int((y1 - y0 + 1) * self.crop_pad)
        px = int((x1 - x0 + 1) * self.crop_pad)
        y0, y1 = max(0, y0 - py), min(h, y1 + py)
        x0, x1 = max(0, x0 - px), min(w, x1 + px)

        rgba = Image.fromarray(np.dstack([np.array(rgb), alpha]), mode="RGBA")
        crop = rgba.crop((x0, y0, x1, y1))
        side = max(crop.size)
        canvas = Image.new("RGB", (side, side), self.bg_rgb)
        canvas.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2), mask=crop.split()[3])
        return canvas, fg_ratio, True
