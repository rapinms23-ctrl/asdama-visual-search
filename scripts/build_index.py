"""Строит локальный векторный индекс по фото карточек (orig + RMBG-1.4 cutout, если доступны)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.catalog import load_catalog
from src.config import load_config
from src.models import EnsembleEncoder


def main() -> int:
    cfg = load_config()
    items = load_catalog(cfg.catalog_csv)

    products: list[dict] = []
    image_paths_rel: list[str] = []
    image_paths_abs: list[Path] = []
    cutout_paths_abs: list[Path] = []
    image_product_idx: list[int] = []

    for item in items:
        valid_rel: list[str] = []
        valid_abs: list[Path] = []
        valid_cut: list[Path] = []
        for rel in item.local_images:
            p = cfg.root / rel
            if p.exists():
                valid_rel.append(rel)
                valid_abs.append(p)
                cut_p = cfg.catalog_cutouts_dir / item.nm_id / p.name
                valid_cut.append(cut_p if cut_p.exists() else p)
        if not valid_abs:
            continue

        p_idx = len(products)
        products.append(
            {
                "nm_id": item.nm_id,
                "title": item.title,
                "brand": item.brand,
                "url": item.url,
                "reviews": item.reviews,
                "rating": item.rating,
                "local_images": valid_rel,
            }
        )
        for rel, abs_p, cut_p in zip(valid_rel, valid_abs, valid_cut):
            image_paths_rel.append(rel)
            image_paths_abs.append(abs_p)
            cutout_paths_abs.append(cut_p)
            image_product_idx.append(p_idx)

    if not image_paths_abs:
        raise RuntimeError("Не найдено локальных фото каталога. Сначала запустите scripts/download_images.py")

    has_cutouts = cfg.catalog_cutouts_dir.exists() and any(
        cp != op for cp, op in zip(cutout_paths_abs, image_paths_abs)
    )
    print(
        f"Индексация: {len(products)} карточек, {len(image_paths_abs)} изображений | "
        f"cutouts={has_cutouts} | энкодеры: {[e.model_id for e in cfg.encoders]}"
    )

    t0 = time.perf_counter()
    ensemble = EnsembleEncoder(cfg.encoders, device=cfg.device, use_fp16=cfg.use_fp16)
    print(f"Устройство инференса: {ensemble.device}")

    embs_orig = ensemble.encode_images(image_paths_abs, batch_size=cfg.batch_size)
    embs_cut = ensemble.encode_images(cutout_paths_abs, batch_size=cfg.batch_size) if has_cutouts else {}
    elapsed = time.perf_counter() - t0

    cfg.index_dir.mkdir(parents=True, exist_ok=True)
    for name, mat in embs_orig.items():
        out_npy = cfg.index_dir / f"embeddings_{name}.npy"
        np.save(out_npy, mat.astype(np.float32))
        print(f"  {name} (orig):   shape={mat.shape} -> {out_npy}")
    for name, mat in embs_cut.items():
        out_npy = cfg.index_dir / f"embeddings_{name}_cutout.npy"
        np.save(out_npy, mat.astype(np.float32))
        print(f"  {name} (cutout): shape={mat.shape} -> {out_npy}")

    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_products": len(products),
        "num_images": len(image_paths_abs),
        "has_cutouts": has_cutouts,
        "encoders": [e.name for e in cfg.encoders],
        "encoder_models": {e.name: e.model_id for e in cfg.encoders},
        "encoder_weights": {e.name: e.weight for e in cfg.encoders},
        "products": products,
        "image_paths": image_paths_rel,
        "image_product_idx": image_product_idx,
    }
    meta_path = cfg.index_dir / "meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Индекс сохранён в {cfg.index_dir} за {elapsed:.2f} сек.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
