from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import AppConfig, ThresholdsConfig
from .models import EnsembleEncoder

STATUS_FOUND = "found"
STATUS_AMBIGUOUS = "ambiguous"
STATUS_NOT_FOUND = "not_found"


@dataclass
class CandidateMatch:
    nm_id: str
    title: str
    brand: str
    url: str
    best_image: str
    images: list[str]
    score: float
    encoder_scores: dict[str, float]
    reviews: int = 0
    rating: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "nm_id": self.nm_id,
            "title": self.title,
            "brand": self.brand,
            "url": self.url,
            "best_image": self.best_image,
            "images": self.images,
            "score": round(self.score, 4),
            "encoder_scores": {k: round(v, 4) for k, v in self.encoder_scores.items()},
            "reviews": self.reviews,
            "rating": self.rating,
        }


@dataclass
class SearchResult:
    status: str  # found | ambiguous | not_found
    message: str
    reason: str
    top_score: float
    margin: float
    elapsed_ms: float
    candidates: list[CandidateMatch]
    thresholds_used: dict[str, float]
    potential_matches: list[CandidateMatch] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.potential_matches is None:
            self.potential_matches = []

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "message": self.message,
            "reason": self.reason,
            "top_score": round(self.top_score, 4),
            "margin": round(self.margin, 4),
            "elapsed_ms": round(self.elapsed_ms, 1),
            "candidates": [c.to_dict() for c in self.candidates],
            "potential_matches": [c.to_dict() for c in self.potential_matches],
            "thresholds_used": {k: round(v, 4) for k, v in self.thresholds_used.items()},
        }


def decide_status(
    candidates: list[CandidateMatch],
    thr: ThresholdsConfig,
    max_candidates: int = 3,
) -> tuple[str, str, str, list[CandidateMatch], float, float]:
    if not candidates:
        return (
            STATUS_NOT_FOUND,
            "Товар не найден в тестовой базе ASDAMA.",
            "Индекс пуст или подходящие кандидаты отсутствуют.",
            [],
            0.0,
            0.0,
        )

    s1 = candidates[0].score
    s2 = candidates[1].score if len(candidates) > 1 else 0.0
    margin = s1 - s2

    if s1 < thr.t_low and not (s1 >= thr.t_margin_low and margin >= thr.m_rescue):
        return (
            STATUS_NOT_FOUND,
            "Товар не найден в тестовой базе ASDAMA.",
            f"Максимальный скор ({s1:.3f}) ниже порога отсечения ({thr.t_low:.3f}), отрыв ({margin:.3f}) недостаточен.",
            candidates[:max_candidates],
            s1,
            margin,
        )

    if s1 >= thr.t_certain:
        return (
            STATUS_FOUND,
            "Товар найден в тестовой базе ASDAMA.",
            f"Очень высокая уверенность: score {s1:.3f} ≥ {thr.t_certain:.3f}.",
            [candidates[0]],
            s1,
            margin,
        )
    if s1 >= thr.t_high and margin >= thr.m_clear:
        return (
            STATUS_FOUND,
            "Товар найден в тестовой базе ASDAMA.",
            f"Уверенное совпадение: score {s1:.3f} ≥ {thr.t_high:.3f} и отрыв {margin:.3f} ≥ {thr.m_clear:.3f}.",
            [candidates[0]],
            s1,
            margin,
        )
    if s1 >= thr.t_low and margin >= thr.m_dominant:
        return (
            STATUS_FOUND,
            "Товар найден в тестовой базе ASDAMA.",
            f"Сильный отрыв лидера: margin {margin:.3f} ≥ {thr.m_dominant:.3f} при score {s1:.3f} ≥ {thr.t_low:.3f}.",
            [candidates[0]],
            s1,
            margin,
        )

    # Ambiguous: return up to max_candidates close matches (at least 2 if available)
    filtered = [c for c in candidates[:max_candidates] if c.score >= max(thr.t_low * 0.92, s1 - thr.ambiguous_delta)]
    if len(filtered) < 2 and len(candidates) >= 2:
        filtered = candidates[:2]
    if s1 < thr.t_low:
        reason = (
            f"Сложный фон снизил общий скор ({s1:.3f} < {thr.t_low:.3f}), "
            f"но #1 заметно отрывается (margin {margin:.3f} ≥ {thr.m_rescue:.3f})."
        )
    else:
        reason = (
            f"В базе несколько визуально похожих вариантов "
            f"(score {s1:.3f}, отрыв {margin:.3f} < {thr.m_clear:.3f})."
        )
    return (
        STATUS_AMBIGUOUS,
        "Точный товар не определён. Показаны наиболее похожие варианты из базы (до 3).",
        reason,
        filtered[:max_candidates],
        s1,
        margin,
    )


def _sim_matrix_max(mat: np.ndarray, q_arr: np.ndarray) -> np.ndarray:
    if q_arr.ndim == 2:
        return (mat @ q_arr.T).max(axis=1).astype(np.float32)
    return (mat @ q_arr).astype(np.float32)


def score_products_from_embeddings(
    query_embs: dict[str, np.ndarray],
    index_embs: dict[str, np.ndarray],
    encoder_weights: dict[str, float],
    product_image_indices: list[list[int]],
    products: list[dict[str, Any]],
    image_paths: list[str],
    card_agg_alpha: float = 1.0,
    cutout_index_embs: dict[str, np.ndarray] | None = None,
    cutout_index_weight: float = 0.0,
) -> list[CandidateMatch]:
    total_weight = sum(encoder_weights.get(name, 0.0) for name in index_embs if name in query_embs)
    if total_weight <= 0:
        raise ValueError("No overlapping encoders between query and index with positive weights")

    per_encoder_image_sims: dict[str, np.ndarray] = {}
    fused_image_sims = np.zeros(len(image_paths), dtype=np.float32)

    for name, mat in index_embs.items():
        if name not in query_embs:
            continue
        w = encoder_weights.get(name, 0.0) / total_weight
        q_arr = query_embs[name]
        sim_orig = _sim_matrix_max(mat, q_arr)
        if cutout_index_embs and name in cutout_index_embs and cutout_index_weight > 0.0:
            sim_cut = _sim_matrix_max(cutout_index_embs[name], q_arr)
            cw = min(1.0, max(0.0, cutout_index_weight))
            sims = (1.0 - cw) * sim_orig + cw * sim_cut
        else:
            sims = sim_orig
        per_encoder_image_sims[name] = sims
        fused_image_sims += w * sims

    candidates: list[CandidateMatch] = []
    for p_idx, prod in enumerate(products):
        img_idxs = product_image_indices[p_idx]
        if not img_idxs:
            continue

        prod_sims = fused_image_sims[img_idxs]
        order = np.argsort(-prod_sims)
        best_local = int(order[0])
        best_img_idx = img_idxs[best_local]
        best_sim = float(prod_sims[best_local])
        if len(prod_sims) >= 2:
            top2_mean = float(0.5 * (prod_sims[order[0]] + prod_sims[order[1]]))
            agg_score = card_agg_alpha * best_sim + (1.0 - card_agg_alpha) * top2_mean
        else:
            agg_score = best_sim

        enc_scores = {
            name: float(per_encoder_image_sims[name][img_idxs].max())
            for name in per_encoder_image_sims
        }
        candidates.append(
            CandidateMatch(
                nm_id=prod["nm_id"],
                title=prod["title"],
                brand=prod.get("brand", ""),
                url=prod["url"],
                best_image=image_paths[best_img_idx],
                images=prod.get("local_images", []),
                score=agg_score,
                encoder_scores=enc_scores,
                reviews=int(prod.get("reviews", 0)),
                rating=str(prod.get("rating", "")),
            )
        )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates


class VisualSearchIndex:
    """Loaded precomputed index arrays + metadata."""

    def __init__(self, index_dir: Path) -> None:
        meta_path = index_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Index not found at {index_dir}. Run `python scripts/build_index.py` first."
            )
        with meta_path.open("r", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.products: list[dict[str, Any]] = self.meta["products"]
        self.image_paths: list[str] = self.meta["image_paths"]
        self.image_product_idx: list[int] = self.meta["image_product_idx"]
        self.encoder_weights: dict[str, float] = self.meta["encoder_weights"]

        self.product_image_indices: list[list[int]] = [[] for _ in self.products]
        for img_idx, p_idx in enumerate(self.image_product_idx):
            self.product_image_indices[p_idx].append(img_idx)

        self.embeddings: dict[str, np.ndarray] = {}
        self.cutout_embeddings: dict[str, np.ndarray] = {}
        for name in self.meta["encoders"]:
            npy_path = index_dir / f"embeddings_{name}.npy"
            if not npy_path.exists():
                raise FileNotFoundError(f"Missing embedding file: {npy_path}")
            self.embeddings[name] = np.load(npy_path).astype(np.float32)
            cut_path = index_dir / f"embeddings_{name}_cutout.npy"
            if cut_path.exists():
                self.cutout_embeddings[name] = np.load(cut_path).astype(np.float32)


class VisualSearchEngine:
    def __init__(self, cfg: AppConfig, load_models: bool = True) -> None:
        self.cfg = cfg
        self.index = VisualSearchIndex(cfg.index_dir)
        self.encoder: EnsembleEncoder | None = None
        if load_models:
            self.encoder = EnsembleEncoder(
                cfg.encoders,
                device=cfg.device,
                use_fp16=cfg.use_fp16,
            )

    def search(
        self,
        image: Image.Image | str | Path,
        thresholds: ThresholdsConfig | None = None,
    ) -> SearchResult:
        if self.encoder is None:
            raise RuntimeError("Models are not loaded in VisualSearchEngine")

        t0 = time.perf_counter()
        query_embs = self.encoder.encode_query_views(
            image,
            tta_mode=self.cfg.query_tta_mode,
            hflip_tta=self.cfg.query_hflip_tta,
        )
        result = self.search_from_embeddings(query_embs, thresholds=thresholds)
        result.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return result

    def search_from_embeddings(
        self,
        query_embs: dict[str, np.ndarray],
        thresholds: ThresholdsConfig | None = None,
    ) -> SearchResult:
        thr = thresholds or self.cfg.thresholds
        weights = {ec.name: ec.weight for ec in self.cfg.encoders}
        candidates = score_products_from_embeddings(
            query_embs=query_embs,
            index_embs=self.index.embeddings,
            encoder_weights=weights,
            product_image_indices=self.index.product_image_indices,
            products=self.index.products,
            image_paths=self.index.image_paths,
            card_agg_alpha=self.cfg.card_agg_alpha,
            cutout_index_embs=self.index.cutout_embeddings or None,
            cutout_index_weight=self.cfg.cutout_index_weight,
        )
        status, message, reason, selected, top_score, margin = decide_status(
            candidates,
            thr=thr,
            max_candidates=self.cfg.max_candidates,
        )
        return SearchResult(
            status=status,
            message=message,
            reason=reason,
            top_score=top_score,
            margin=margin,
            elapsed_ms=0.0,
            candidates=selected,
            potential_matches=candidates[:10],
            thresholds_used={
                "t_low": thr.t_low,
                "t_high": thr.t_high,
                "m_clear": thr.m_clear,
                "m_dominant": thr.m_dominant,
                "t_certain": thr.t_certain,
                "t_margin_low": thr.t_margin_low,
                "m_rescue": thr.m_rescue,
                "ambiguous_delta": thr.ambiguous_delta,
            },
        )
