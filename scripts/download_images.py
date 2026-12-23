"""Скачивает изображения карточек каталога с WB CDN и обновляет local_images в catalog.csv."""

from __future__ import annotations

import argparse
import io
import re
import sys
from pathlib import Path

import httpx
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.catalog import load_catalog, save_catalog
from src.config import load_config

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
}


def expand_extra_urls(first_url: str, max_images: int) -> list[str]:
    """Пытается добавить 2.webp, 3.webp... по шаблону первой ссылки карточки."""
    urls = [first_url]
    if max_images <= 1:
        return urls
    match = re.search(r"(/images/[^/]+/)(\d+)(\.webp|\.jpg|\.jpeg)(\?.*)?$", first_url)
    if not match:
        return urls
    prefix, num_str, ext, query = match.group(1), match.group(2), match.group(3), match.group(4) or ""
    if num_str != "1":
        return urls
    for idx in range(2, max_images + 1):
        candidate = first_url[: match.start()] + f"{prefix}{idx}{ext}{query}"
        urls.append(candidate)
    return urls


def save_as_jpg(content: bytes, out_path: Path) -> bool:
    try:
        with Image.open(io.BytesIO(content)) as img:
            rgb = img.convert("RGB")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(out_path, format="JPEG", quality=92, optimize=True)
        return True
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Скачивание фото карточек каталога ASDAMA")
    parser.add_argument("--max-per-card", type=int, default=3, help="Максимум фото на одну карточку (1..5)")
    parser.add_argument("--force", action="store_true", help="Перекачивать уже существующие файлы")
    parser.add_argument("--timeout", type=float, default=15.0, help="Таймаут запроса в секундах")
    args = parser.parse_args()

    cfg = load_config()
    items = load_catalog(cfg.catalog_csv)
    print(f"Карточек в каталоге: {len(items)} | макс. фото на карточку: {args.max_per_card}")

    total_saved = 0
    cards_with_imgs = 0
    cards_failed = 0

    with httpx.Client(headers=HEADERS, timeout=args.timeout, follow_redirects=True) as client:
        for item in tqdm(items, desc="Скачивание фото"):
            card_dir = cfg.catalog_images_dir / item.nm_id
            candidates: list[str] = []
            for u in item.image_urls:
                if u not in candidates:
                    candidates.append(u)
            if len(candidates) == 1 and args.max_per_card > 1:
                candidates = expand_extra_urls(candidates[0], args.max_per_card)

            local_rel: list[str] = []
            for idx, url in enumerate(candidates[: args.max_per_card]):
                out_path = card_dir / f"{idx + 1}.jpg"
                if out_path.exists() and not args.force:
                    local_rel.append(out_path.relative_to(cfg.root).as_posix())
                    continue
                try:
                    resp = client.get(url)
                    if resp.status_code == 200 and len(resp.content) > 1000:
                        if save_as_jpg(resp.content, out_path):
                            local_rel.append(out_path.relative_to(cfg.root).as_posix())
                            total_saved += 1
                    elif resp.status_code == 404 and idx >= 1:
                        break
                except httpx.HTTPError:
                    if idx >= 1:
                        break

            item.local_images = local_rel
            if local_rel:
                cards_with_imgs += 1
            else:
                cards_failed += 1

    save_catalog(cfg.catalog_csv, items)
    print(
        f"Готово! Карточек с фото: {cards_with_imgs}/{len(items)} "
        f"(без фото: {cards_failed}, новых файлов: {total_saved})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
