from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CatalogItem:
    nm_id: str
    title: str
    url: str
    brand: str
    image_urls: list[str]
    local_images: list[str]
    reviews: int = 0
    rating: str = ""

    def to_dict(self) -> dict:
        return {
            "nm_id": self.nm_id,
            "title": self.title,
            "url": self.url,
            "brand": self.brand,
            "image_urls": self.image_urls,
            "local_images": self.local_images,
            "reviews": self.reviews,
            "rating": self.rating,
        }


def _parse_list_field(raw: str | None) -> list[str]:
    if not raw:
        return []
    text = raw.strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            data = json.loads(text)
            return [str(x).strip() for x in data if str(x).strip()]
        except json.JSONDecodeError:
            pass
    return [part.strip() for part in text.split("|") if part.strip()]


def load_catalog(csv_path: Path) -> list[CatalogItem]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Catalog CSV not found: {csv_path}")

    items: list[CatalogItem] = []
    seen: set[str] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nm_id = str(row.get("nm_id", "")).strip()
            if not nm_id or nm_id in seen:
                continue
            seen.add(nm_id)
            title = str(row.get("title", "")).strip()
            url = str(row.get("url", "")).strip() or f"https://www.wildberries.ru/catalog/{nm_id}/detail.aspx"
            brand = str(row.get("brand", "")).strip()
            image_urls = _parse_list_field(row.get("image_urls"))
            local_images = _parse_list_field(row.get("local_images"))
            try:
                reviews = int(row.get("reviews") or 0)
            except ValueError:
                reviews = 0
            rating = str(row.get("rating", "")).strip()
            items.append(
                CatalogItem(
                    nm_id=nm_id,
                    title=title,
                    url=url,
                    brand=brand,
                    image_urls=image_urls,
                    local_images=local_images,
                    reviews=reviews,
                    rating=rating,
                )
            )
    return items


def save_catalog(csv_path: Path, items: list[CatalogItem]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "nm_id",
        "title",
        "url",
        "brand",
        "reviews",
        "rating",
        "image_urls",
        "local_images",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            writer.writerow(
                {
                    "nm_id": item.nm_id,
                    "title": item.title,
                    "url": item.url,
                    "brand": item.brand,
                    "reviews": item.reviews,
                    "rating": item.rating,
                    "image_urls": " | ".join(item.image_urls),
                    "local_images": " | ".join(item.local_images),
                }
            )
