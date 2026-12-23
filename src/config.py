from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class EncoderConfig:
    name: str
    model_id: str
    weight: float


@dataclass
class ThresholdsConfig:
    t_low: float = 0.6408
    t_high: float = 0.7459
    m_clear: float = 0.02
    m_dominant: float = 0.14
    t_certain: float = 0.84
    t_margin_low: float = 0.52
    m_rescue: float = 0.04
    ambiguous_delta: float = 0.10


@dataclass
class AppConfig:
    root: Path
    catalog_csv: Path
    catalog_images_dir: Path
    catalog_cutouts_dir: Path
    index_dir: Path
    queries_manifest: Path
    queries_dir: Path
    eval_report_json: Path
    device: str
    use_fp16: bool
    batch_size: int
    encoders: list[EncoderConfig]
    card_agg_alpha: float
    cutout_index_weight: float
    query_tta_mode: str
    query_hflip_tta: bool
    max_candidates: int
    thresholds: ThresholdsConfig
    web_host: str
    web_port: int
    raw: dict[str, Any] = field(default_factory=dict)


def _resolve(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (root / p)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    root = path.resolve().parent
    paths = raw.get("paths", {})
    models = raw.get("models", {})
    search = raw.get("search", {})
    thr = search.get("thresholds", {})
    web = raw.get("web", {})

    encoders = [
        EncoderConfig(
            name=str(e["name"]),
            model_id=str(e["model_id"]),
            weight=float(e.get("weight", 1.0)),
        )
        for e in models.get("encoders", [])
    ]
    if not encoders:
        raise ValueError("config.yaml must define at least one encoder in models.encoders")

    return AppConfig(
        root=root,
        catalog_csv=_resolve(root, paths.get("catalog_csv", "data/catalog.csv")),
        catalog_images_dir=_resolve(root, paths.get("catalog_images_dir", "data/images")),
        catalog_cutouts_dir=_resolve(root, paths.get("catalog_cutouts_dir", "data/images_cutout")),
        index_dir=_resolve(root, paths.get("index_dir", "data/index")),
        queries_manifest=_resolve(root, paths.get("queries_manifest", "data/queries/manifest.csv")),
        queries_dir=_resolve(root, paths.get("queries_dir", "data/queries")),
        eval_report_json=_resolve(root, paths.get("eval_report_json", "data/eval_report.json")),
        device=str(models.get("device", "auto")),
        use_fp16=bool(models.get("use_fp16", True)),
        batch_size=int(models.get("batch_size", 32)),
        encoders=encoders,
        card_agg_alpha=float(search.get("card_agg_alpha", 1.0)),
        cutout_index_weight=float(search.get("cutout_index_weight", 0.80)),
        query_tta_mode=str(search.get("query_tta_mode", "rot_crop")),
        query_hflip_tta=bool(search.get("query_hflip_tta", True)),
        max_candidates=int(search.get("max_candidates", 3)),
        thresholds=ThresholdsConfig(
            t_low=float(thr.get("t_low", 0.6408)),
            t_high=float(thr.get("t_high", 0.7459)),
            m_clear=float(thr.get("m_clear", 0.02)),
            m_dominant=float(thr.get("m_dominant", 0.14)),
            t_certain=float(thr.get("t_certain", 0.84)),
            t_margin_low=float(thr.get("t_margin_low", 0.52)),
            m_rescue=float(thr.get("m_rescue", 0.04)),
            ambiguous_delta=float(thr.get("ambiguous_delta", 0.10)),
        ),
        web_host=str(web.get("host", "127.0.0.1")),
        web_port=int(web.get("port", 8000)),
        raw=raw,
    )
