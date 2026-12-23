"""Скачивает тестовые фото из отзывов Wildberries в data/queries/{in_db,out_of_db}/ и формирует manifest.csv."""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import httpx
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
}


def download_jpg(client: httpx.Client, url: str, out_path: Path) -> bool:
    candidates = [url]
    # На WB CDN для отзывов часто доступны full-size (/fs.webp) вместо превью (/ms.webp, /tm.webp)
    for token in ("/ms.", "/tm."):
        if token in url:
            candidates.insert(0, url.replace(token, "/fs."))

    for cand in candidates:
        try:
            resp = client.get(cand)
            if resp.status_code == 200 and len(resp.content) > 1500:
                with Image.open(io.BytesIO(resp.content)) as img:
                    rgb = img.convert("RGB")
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    rgb.save(out_path, format="JPEG", quality=92, optimize=True)
                return True
        except Exception:
            continue
    return False


def main() -> int:
    cfg = load_config()
    src_json = Path(sys.argv[1]) if len(sys.argv) > 1 else (cfg.queries_dir / "review_urls.json")
    if not src_json.exists():
        raise FileNotFoundError(f"Missing {src_json}")

    with src_json.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)

    manifest_rows: list[dict[str, str]] = []
    with httpx.Client(headers=HEADERS, timeout=20.0, follow_redirects=True) as client:
        for split in ("in_db", "out_of_db"):
            items = data.get(split, [])
            counters: dict[str, int] = {}
            for item in items:
                nm_id = str(item.get("nm_id", "")).strip()
                url = str(item.get("photo_url", "")).strip()
                if not url:
                    continue
                counters[nm_id] = counters.get(nm_id, 0) + 1
                fname = f"{split}/{nm_id}_{counters[nm_id]}.jpg"
                out_path = cfg.queries_dir / fname
                ok = download_jpg(client, url, out_path)
                status = "OK" if ok else "FAIL"
                print(f"[{status}] {fname} <- {url}")
                if ok:
                    manifest_rows.append(
                        {
                            "filename": fname,
                            "expected_nm_id": nm_id if split == "in_db" else "",
                            "split": split,
                            "source_nm_id": nm_id,
                            "source_url": url,
                            "notes": str(item.get("note", "")).strip(),
                        }
                    )

    manifest_path = cfg.queries_manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["filename", "expected_nm_id", "split", "source_nm_id", "source_url", "notes"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Сохранено тестовых фото: {len(manifest_rows)} -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
