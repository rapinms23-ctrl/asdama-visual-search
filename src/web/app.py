from __future__ import annotations

import csv
import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from ..config import load_config
from ..search import VisualSearchEngine

CFG = load_config()
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATE: dict[str, Any] = {"engine": None}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STATE["engine"] = VisualSearchEngine(CFG, load_models=True)
    yield
    STATE["engine"] = None


app = FastAPI(title="ASDAMA Visual Search", lifespan=lifespan)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if CFG.catalog_images_dir.exists():
    app.mount("/catalog-images", StaticFiles(directory=str(CFG.catalog_images_dir)), name="catalog-images")
if CFG.catalog_cutouts_dir.exists():
    app.mount("/catalog-cutouts", StaticFiles(directory=str(CFG.catalog_cutouts_dir)), name="catalog-cutouts")
if CFG.queries_dir.exists():
    app.mount("/query-images", StaticFiles(directory=str(CFG.queries_dir)), name="query-images")


def _engine() -> VisualSearchEngine:
    eng = STATE.get("engine")
    if eng is None:
        eng = VisualSearchEngine(CFG, load_models=True)
        STATE["engine"] = eng
    return eng


def _rel_to_web_url(rel_path: str, prefix: str, mount: str) -> str:
    norm = rel_path.replace("\\", "/")
    if norm.startswith(prefix):
        return f"/{mount}/{norm[len(prefix):]}"
    return f"/{norm}"


def _cutout_web_url(rel_path: str) -> str:
    """Возвращает URL вырезки RMBG-1.4 для фото каталога, если она существует на диске."""
    norm = rel_path.replace("\\", "/")
    if not norm.startswith("data/images/"):
        return ""
    sub = norm[len("data/images/") :]
    if (CFG.catalog_cutouts_dir / sub).exists():
        return f"/catalog-cutouts/{sub}"
    return ""


def _format_candidate(cand: dict[str, Any]) -> None:
    cand["best_image_url"] = _rel_to_web_url(cand["best_image"], "data/images/", "catalog-images")
    cand["best_cutout_url"] = _cutout_web_url(cand["best_image"])
    cand["image_urls"] = [
        _rel_to_web_url(p, "data/images/", "catalog-images")
        for p in cand.get("images", [])
    ]
    cand["cutout_urls"] = [_cutout_web_url(p) for p in cand.get("images", [])]


def _format_result(res_dict: dict[str, Any]) -> dict[str, Any]:
    for cand in res_dict.get("candidates", []):
        _format_candidate(cand)
    for cand in res_dict.get("potential_matches", []):
        _format_candidate(cand)
    return res_dict


@app.get("/", response_class=HTMLResponse)
def index_page():
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(html_path)


@app.get("/api/health")
def health():
    eng = _engine()
    return {
        "status": "ok",
        "num_products": len(eng.index.products),
        "num_images": len(eng.index.image_paths),
        "encoders": eng.index.meta.get("encoder_models", {}),
        "device": str(eng.encoder.device) if eng.encoder else "unknown",
        "thresholds": {
            "t_low": CFG.thresholds.t_low,
            "t_high": CFG.thresholds.t_high,
            "m_clear": CFG.thresholds.m_clear,
            "m_dominant": CFG.thresholds.m_dominant,
            "t_certain": CFG.thresholds.t_certain,
            "t_margin_low": CFG.thresholds.t_margin_low,
            "m_rescue": CFG.thresholds.m_rescue,
            "ambiguous_delta": CFG.thresholds.ambiguous_delta,
        },
    }


@app.get("/api/catalog")
def get_catalog(q: str = Query(default="", max_length=100)):
    eng = _engine()
    needle = q.strip().lower()
    items = []
    for prod in eng.index.products:
        if needle and needle not in prod["title"].lower() and needle not in prod["nm_id"]:
            continue
        first_img = prod["local_images"][0] if prod.get("local_images") else ""
        items.append(
            {
                "nm_id": prod["nm_id"],
                "title": prod["title"],
                "brand": prod.get("brand", ""),
                "url": prod["url"],
                "reviews": prod.get("reviews", 0),
                "rating": prod.get("rating", ""),
                "image_url": _rel_to_web_url(first_img, "data/images/", "catalog-images") if first_img else "",
                "images_count": len(prod.get("local_images", [])),
            }
        )
    return {"total": len(items), "items": items}


@app.get("/api/samples")
def get_samples():
    if not CFG.queries_manifest.exists():
        return {"items": []}
    eng = _engine()
    catalog_map = {p["nm_id"]: p["title"] for p in eng.index.products}
    items = []
    with CFG.queries_manifest.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rel = str(row.get("filename", "")).strip()
            if not rel:
                continue
            full = CFG.queries_dir / rel
            if not full.exists():
                continue
            exp_id = str(row.get("expected_nm_id", "")).strip()
            items.append(
                {
                    "filename": rel,
                    "image_url": f"/query-images/{rel.replace(chr(92), '/')}",
                    "split": "in_db" if (exp_id and exp_id in catalog_map) else "out_of_db",
                    "expected_nm_id": exp_id,
                    "expected_title": catalog_map.get(exp_id, ""),
                    "notes": str(row.get("notes", "")).strip(),
                }
            )
    return {"items": items}


@app.get("/api/eval-report")
def get_eval_report():
    if not CFG.eval_report_json.exists():
        return {"available": False}
    with CFG.eval_report_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    data["available"] = True
    return data


@app.post("/api/search")
async def search_upload(file: UploadFile = File(...)):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Пустой файл")
    try:
        with Image.open(io.BytesIO(content)) as img:
            rgb = img.convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Не удалось открыть изображение: {exc}")

    eng = _engine()
    result = eng.search(rgb).to_dict()
    return _format_result(result)


@app.post("/api/search-sample")
def search_sample(filename: str = Query(...)):
    safe_path = (CFG.queries_dir / filename).resolve()
    if not str(safe_path).startswith(str(CFG.queries_dir.resolve())) or not safe_path.exists():
        raise HTTPException(status_code=404, detail="Тестовый файл не найден")
    eng = _engine()
    result = eng.search(safe_path).to_dict()
    result["query_image_url"] = f"/query-images/{filename.replace(chr(92), '/')}"
    return _format_result(result)


def main():
    import uvicorn

    uvicorn.run(
        "src.web.app:app",
        host=CFG.web_host,
        port=CFG.web_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
