"""Импортирует JSON со списком карточек WB в data/catalog.csv."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.catalog import CatalogItem, save_catalog
from src.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Импорт карточек WB из JSON в catalog.csv")
    parser.add_argument("input_json", help="Путь к JSON файлу с ключом 'catalog' или массивом карточек")
    parser.add_argument("--out", default=None, help="Куда сохранить catalog.csv (по умолчанию из config.yaml)")
    parser.add_argument("--limit", type=int, default=150, help="Максимум карточек (по умолчанию 150)")
    args = parser.parse_args()

    cfg = load_config()
    src = Path(args.input_json)
    with src.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)

    raw_items = data["catalog"] if isinstance(data, dict) and "catalog" in data else data
    if not isinstance(raw_items, list):
        raise ValueError("Expected a JSON list or an object with 'catalog' list")

    items: list[CatalogItem] = []
    seen: set[str] = set()
    for row in raw_items:
        nm_id = str(row.get("nm_id") or row.get("id") or "").strip()
        if not nm_id or nm_id in seen:
            continue
        seen.add(nm_id)
        title = str(row.get("title") or "").strip()
        brand = str(row.get("brand") or "").strip()
        if not brand and " / " in title:
            brand = title.split(" / ", 1)[0].strip()
        url = str(row.get("url") or f"https://www.wildberries.ru/catalog/{nm_id}/detail.aspx").strip()
        img = row.get("image_urls") or row.get("img") or []
        if isinstance(img, str):
            image_urls = [img.strip()] if img.strip() else []
        else:
            image_urls = [str(x).strip() for x in img if str(x).strip()]
        try:
            reviews = int(row.get("reviews") or 0)
        except (TypeError, ValueError):
            reviews = 0
        rating = str(row.get("rating") or "").strip()

        items.append(
            CatalogItem(
                nm_id=nm_id,
                title=title,
                url=url,
                brand=brand,
                image_urls=image_urls,
                local_images=[],
                reviews=reviews,
                rating=rating,
            )
        )
        if len(items) >= args.limit:
            break

    out_path = Path(args.out) if args.out else cfg.catalog_csv
    save_catalog(out_path, items)
    print(f"Сохранено {len(items)} уникальных карточек в {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
