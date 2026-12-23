"""Оценка качества поиска и калибровка порогов на реальных фото из отзывов."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ThresholdsConfig, load_config
from src.search import (
    STATUS_AMBIGUOUS,
    STATUS_FOUND,
    STATUS_NOT_FOUND,
    VisualSearchEngine,
    decide_status,
    score_products_from_embeddings,
)


def load_manifest(manifest_path: Path, queries_dir: Path) -> list[dict[str, str]]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    rows: list[dict[str, str]] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel = str(row.get("filename", "")).strip()
            if not rel:
                continue
            full_path = queries_dir / rel if not Path(rel).is_absolute() else Path(rel)
            if not full_path.exists():
                print(f"[warn] файл запроса не найден и будет пропущен: {full_path}")
                continue
            rows.append(
                {
                    "filename": rel,
                    "path": str(full_path),
                    "expected_nm_id": str(row.get("expected_nm_id", "")).strip(),
                    "split": str(row.get("split", "")).strip().lower(),
                    "source_url": str(row.get("source_url", "")).strip(),
                    "notes": str(row.get("notes", "")).strip(),
                }
            )
    return rows


def evaluate_thresholds(
    records: list[dict[str, Any]],
    thr: ThresholdsConfig,
    max_candidates: int = 3,
) -> dict[str, Any]:
    in_db_total = 0
    in_db_exact_found = 0
    in_db_ambiguous_with_true = 0
    in_db_wrong_found = 0
    in_db_missed_not_found = 0
    in_db_top1_raw = 0
    in_db_top3_raw = 0

    out_db_total = 0
    out_db_correct_not_found = 0
    out_db_ambiguous = 0
    out_db_false_found = 0

    details: list[dict[str, Any]] = []

    for rec in records:
        candidates = rec["candidates"]
        status, message, _reason, selected, s1, margin = decide_status(candidates, thr, max_candidates=max_candidates)
        expected = rec["expected_nm_id"]
        is_in_db = rec["is_in_db"]

        raw_top1_ok = bool(candidates and candidates[0].nm_id == expected)
        raw_top3_ok = any(c.nm_id == expected for c in candidates[:3])
        sel_ids = [c.nm_id for c in selected]

        outcome = "unknown"
        if is_in_db:
            in_db_total += 1
            if raw_top1_ok:
                in_db_top1_raw += 1
            if raw_top3_ok:
                in_db_top3_raw += 1

            if status == STATUS_FOUND:
                if sel_ids and sel_ids[0] == expected:
                    in_db_exact_found += 1
                    outcome = "exact_hit"
                else:
                    in_db_wrong_found += 1
                    outcome = "wrong_exact"
            elif status == STATUS_AMBIGUOUS:
                if expected in sel_ids:
                    in_db_ambiguous_with_true += 1
                    outcome = "ambiguous_hit"
                else:
                    in_db_wrong_found += 1
                    outcome = "ambiguous_miss"
            else:
                in_db_missed_not_found += 1
                outcome = "false_reject"
        else:
            out_db_total += 1
            if status == STATUS_NOT_FOUND:
                out_db_correct_not_found += 1
                outcome = "correct_reject"
            elif status == STATUS_AMBIGUOUS:
                out_db_ambiguous += 1
                outcome = "ambiguous_out_of_db"
            else:
                out_db_false_found += 1
                outcome = "false_accept"

        details.append(
            {
                "filename": rec["filename"],
                "split": "in_db" if is_in_db else "out_of_db",
                "expected_nm_id": expected,
                "pred_status": status,
                "pred_ids": sel_ids,
                "top1_nm_id": candidates[0].nm_id if candidates else "",
                "top1_title": candidates[0].title if candidates else "",
                "top1_score": round(s1, 4),
                "margin": round(margin, 4),
                "outcome": outcome,
                "notes": rec.get("notes", ""),
            }
        )

    # Целевая метрика калибровки:
    # - максимальная точность exact_hit и correct_reject
    # - жёсткий штраф за ложное утверждение (wrong_exact / false_accept)
    total = in_db_total + out_db_total
    safe_hits = in_db_exact_found + out_db_correct_not_found
    soft_hits = in_db_ambiguous_with_true * 0.55 + out_db_ambiguous * 0.30
    penalties = in_db_wrong_found * 1.5 + out_db_false_found * 1.5 + in_db_missed_not_found * 0.8
    objective = (safe_hits + soft_hits - penalties) / max(1, total)

    return {
        "thresholds": {
            "t_low": round(thr.t_low, 4),
            "t_high": round(thr.t_high, 4),
            "m_clear": round(thr.m_clear, 4),
            "m_dominant": round(thr.m_dominant, 4),
            "t_certain": round(thr.t_certain, 4),
            "t_margin_low": round(thr.t_margin_low, 4),
            "m_rescue": round(thr.m_rescue, 4),
            "ambiguous_delta": round(thr.ambiguous_delta, 4),
        },
        "summary": {
            "total_queries": total,
            "in_db_total": in_db_total,
            "in_db_top1_raw_acc": round(in_db_top1_raw / max(1, in_db_total), 4),
            "in_db_top3_raw_acc": round(in_db_top3_raw / max(1, in_db_total), 4),
            "in_db_exact_found": in_db_exact_found,
            "in_db_ambiguous_with_true": in_db_ambiguous_with_true,
            "in_db_wrong_found": in_db_wrong_found,
            "in_db_missed_not_found": in_db_missed_not_found,
            "out_db_total": out_db_total,
            "out_db_correct_not_found": out_db_correct_not_found,
            "out_db_ambiguous": out_db_ambiguous,
            "out_db_false_found": out_db_false_found,
            "strict_acc": round((in_db_exact_found + out_db_correct_not_found) / max(1, total), 4),
            "safe_or_ambiguous_rate": round(
                (in_db_exact_found + in_db_ambiguous_with_true + out_db_correct_not_found) / max(1, total),
                4,
            ),
            "objective": round(objective, 4),
        },
        "details": details,
    }


def calibrate(records: list[dict[str, Any]], max_candidates: int = 3) -> ThresholdsConfig:
    in_scores = sorted(r["candidates"][0].score for r in records if r["is_in_db"] and r["candidates"])
    out_scores = sorted(r["candidates"][0].score for r in records if not r["is_in_db"] and r["candidates"])
    all_scores = sorted(set(round(s, 3) for s in (in_scores + out_scores)))

    if not all_scores:
        return ThresholdsConfig()

    min_s = max(0.30, min(all_scores) - 0.05)
    max_s = min(0.95, max(all_scores) + 0.05)
    t_low_grid = np.linspace(min_s, min(0.80, max_s), 22)
    t_high_grid = np.linspace(max(0.45, min_s + 0.04), max_s, 22)
    m_clear_grid = [0.02, 0.035, 0.05, 0.07, 0.10]
    t_certain_grid = [0.78, 0.84, 0.90]

    best_obj = -1e9
    best_thr = ThresholdsConfig()

    for t_low in t_low_grid:
        for t_high in t_high_grid:
            if t_high < t_low + 0.03:
                continue
            for m_clear in m_clear_grid:
                for t_certain in t_certain_grid:
                    if t_certain < t_high + 0.04:
                        continue
                    thr = ThresholdsConfig(
                        t_low=float(round(t_low, 4)),
                        t_high=float(round(t_high, 4)),
                        m_clear=float(round(m_clear, 4)),
                        t_certain=float(round(t_certain, 4)),
                        ambiguous_delta=0.10,
                    )
                    res = evaluate_thresholds(records, thr, max_candidates=max_candidates)
                    obj = res["summary"]["objective"]
                    if obj > best_obj:
                        best_obj = obj
                        best_thr = thr
    return best_thr


def update_config_thresholds(config_path: Path, thr: ThresholdsConfig) -> None:
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    data.setdefault("search", {}).setdefault("thresholds", {})
    data["search"]["thresholds"].update(
        {
            "t_low": round(thr.t_low, 4),
            "t_high": round(thr.t_high, 4),
            "m_clear": round(thr.m_clear, 4),
            "m_dominant": round(thr.m_dominant, 4),
            "t_certain": round(thr.t_certain, 4),
            "t_margin_low": round(thr.t_margin_low, 4),
            "m_rescue": round(thr.m_rescue, 4),
            "ambiguous_delta": round(thr.ambiguous_delta, 4),
        }
    )
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Оценка и калибровка порогов визуального поиска")
    parser.add_argument("--calibrate", action="store_true", help="Подобрать оптимальные пороги")
    parser.add_argument("--write-config", action="store_true", help="Записать подобранные пороги в config.yaml")
    args = parser.parse_args()

    cfg = load_config()
    rows = load_manifest(cfg.queries_manifest, cfg.queries_dir)
    if not rows:
        raise RuntimeError("Нет тестовых фото в manifest.csv")

    engine = VisualSearchEngine(cfg, load_models=True)
    assert engine.encoder is not None
    weights = {ec.name: ec.weight for ec in cfg.encoders}
    catalog_ids = {p["nm_id"] for p in engine.index.products}

    records: list[dict[str, Any]] = []
    for row in rows:
        q_embs = engine.encoder.encode_query_views(
            row["path"],
            tta_mode=cfg.query_tta_mode,
            hflip_tta=cfg.query_hflip_tta,
        )
        cands = score_products_from_embeddings(
            query_embs=q_embs,
            index_embs=engine.index.embeddings,
            encoder_weights=weights,
            product_image_indices=engine.index.product_image_indices,
            products=engine.index.products,
            image_paths=engine.index.image_paths,
            card_agg_alpha=cfg.card_agg_alpha,
            cutout_index_embs=engine.index.cutout_embeddings or None,
            cutout_index_weight=cfg.cutout_index_weight,
        )
        is_in_db = bool(row["expected_nm_id"]) and (row["expected_nm_id"] in catalog_ids)
        records.append(
            {
                "filename": row["filename"],
                "expected_nm_id": row["expected_nm_id"],
                "is_in_db": is_in_db,
                "notes": row["notes"],
                "candidates": cands[: max(5, cfg.max_candidates)],
            }
        )

    thr = calibrate(records, max_candidates=cfg.max_candidates) if args.calibrate else cfg.thresholds
    report = evaluate_thresholds(records, thr, max_candidates=cfg.max_candidates)

    # Распределение скоров для наглядности
    in_scores = [r["candidates"][0].score for r in records if r["is_in_db"] and r["candidates"]]
    out_scores = [r["candidates"][0].score for r in records if not r["is_in_db"] and r["candidates"]]
    report["score_stats"] = {
        "in_db_min": round(min(in_scores), 4) if in_scores else None,
        "in_db_median": round(float(np.median(in_scores)), 4) if in_scores else None,
        "in_db_max": round(max(in_scores), 4) if in_scores else None,
        "out_db_min": round(min(out_scores), 4) if out_scores else None,
        "out_db_median": round(float(np.median(out_scores)), 4) if out_scores else None,
        "out_db_max": round(max(out_scores), 4) if out_scores else None,
    }

    cfg.eval_report_json.parent.mkdir(parents=True, exist_ok=True)
    with cfg.eval_report_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if args.calibrate and args.write_config:
        update_config_thresholds(cfg.root / "config.yaml", thr)
        print("Обновлены пороги в config.yaml:", report["thresholds"])

    s = report["summary"]
    print("\n=== Сводка оценки ===")
    print(f"Всего тестовых фото: {s['total_queries']} (in_db={s['in_db_total']}, out_of_db={s['out_db_total']})")
    print(f"Пороги: {report['thresholds']}")
    print(f"Raw Top-1 recall (in_db): {s['in_db_top1_raw_acc']*100:.1f}% | Top-3: {s['in_db_top3_raw_acc']*100:.1f}%")
    print(
        f"in_db: exact={s['in_db_exact_found']}, ambiguous_hit={s['in_db_ambiguous_with_true']}, "
        f"wrong={s['in_db_wrong_found']}, false_reject={s['in_db_missed_not_found']}"
    )
    print(
        f"out_of_db: correct_reject={s['out_db_correct_not_found']}, "
        f"ambiguous={s['out_db_ambiguous']}, false_accept={s['out_db_false_found']}"
    )
    print(f"Strict accuracy: {s['strict_acc']*100:.1f}% | Safe/Ambiguous rate: {s['safe_or_ambiguous_rate']*100:.1f}%")
    print("Score stats:", report["score_stats"])
    print("\nДетали по каждому запросу:")
    for d in report["details"]:
        print(
            f"  [{d['split']:9s}] {d['filename']:28s} | exp={d['expected_nm_id'] or '-':10s} | "
            f"pred={d['pred_status']:9s} {d['pred_ids']} | s1={d['top1_score']:.3f} m={d['margin']:.3f} | {d['outcome']}"
        )
    print(f"\nОтчёт сохранён: {cfg.eval_report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
