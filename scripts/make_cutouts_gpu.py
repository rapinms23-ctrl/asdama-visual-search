"""Вырезает фон со всех фото карточек каталога (data/images/) в data/images_cutout/ с помощью briaai/RMBG-1.4 на GPU."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.catalog import load_catalog
from src.config import load_config
from src.segmentation import ForegroundExtractor


def main() -> int:
    parser = argparse.ArgumentParser(description="Вырезание фона на GPU через briaai/RMBG-1.4")
    parser.add_argument("--out-dir", default="data/images_cutout", help="Куда сохранять вырезки")
    parser.add_argument("--force", action="store_true", help="Пересоздавать существующие файлы")
    parser.add_argument("--max-per-card", type=int, default=3, help="Максимум фото на карточку")
    args = parser.parse_args()

    cfg = load_config()
    items = load_catalog(cfg.catalog_csv)
    out_root = cfg.root / args.out_dir

    tasks: list[tuple[Path, Path]] = []
    for item in items:
        for rel in item.local_images[: args.max_per_card]:
            src = cfg.root / rel
            if not src.exists():
                continue
            dst = out_root / item.nm_id / src.name
            if dst.exists() and not args.force:
                continue
            tasks.append((src, dst))

    print(f"Вырезка фона (RMBG-1.4 GPU): {len(tasks)} изображений -> {out_root}")
    if not tasks:
        return 0

    t0 = time.perf_counter()
    extractor = ForegroundExtractor(device=cfg.device)
    cut_ok = 0
    fallbacks = 0
    for src, dst in tqdm(tasks, desc="RMBG-1.4"):
        cut_img, _fg, was_cut = extractor.extract(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        cut_img.save(dst, format="JPEG", quality=92, optimize=True)
        if was_cut:
            cut_ok += 1
        else:
            fallbacks += 1

    print(
        f"Готово за {time.perf_counter() - t0:.1f} сек! "
        f"Вырезано: {cut_ok}, fallback (оставлен оригинал): {fallbacks}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
