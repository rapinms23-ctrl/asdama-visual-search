from __future__ import annotations

import unittest

from src.config import ThresholdsConfig
from src.search import (
    STATUS_AMBIGUOUS,
    STATUS_FOUND,
    STATUS_NOT_FOUND,
    CandidateMatch,
    decide_status,
)


def _cand(nm_id: str, score: float) -> CandidateMatch:
    return CandidateMatch(
        nm_id=nm_id,
        title=f"ASDAMA 3D/Товар {nm_id}",
        brand="ASDAMA 3D",
        url=f"https://www.wildberries.ru/catalog/{nm_id}/detail.aspx",
        best_image=f"data/images/{nm_id}/1.jpg",
        images=[f"data/images/{nm_id}/1.jpg"],
        score=score,
        encoder_scores={"siglip": score, "dinov2": score},
    )


class TestDecideStatus(unittest.TestCase):
    def setUp(self) -> None:
        self.thr = ThresholdsConfig(
            t_low=0.64,
            t_high=0.74,
            m_clear=0.02,
            m_dominant=0.14,
            t_certain=0.84,
            t_margin_low=0.52,
            m_rescue=0.04,
            ambiguous_delta=0.10,
        )

    def test_empty_candidates_returns_not_found(self) -> None:
        status, _msg, reason, sel, s1, margin = decide_status([], self.thr)
        self.assertEqual(status, STATUS_NOT_FOUND)
        self.assertEqual(sel, [])
        self.assertEqual(s1, 0.0)
        self.assertEqual(margin, 0.0)
        self.assertTrue(reason)

    def test_low_score_low_margin_returns_not_found(self) -> None:
        cands = [_cand("1", 0.58), _cand("2", 0.57), _cand("3", 0.50)]
        status, _msg, _reason, sel, _s1, _m = decide_status(cands, self.thr)
        self.assertEqual(status, STATUS_NOT_FOUND)
        self.assertEqual(len(sel), 3)

    def test_very_high_score_returns_found_even_with_small_margin(self) -> None:
        cands = [_cand("1", 0.86), _cand("2", 0.855)]
        status, _msg, reason, sel, _s1, _m = decide_status(cands, self.thr)
        self.assertEqual(status, STATUS_FOUND)
        self.assertEqual([c.nm_id for c in sel], ["1"])
        self.assertIn("Очень высокая", reason)

    def test_high_score_and_clear_margin_returns_found(self) -> None:
        cands = [_cand("1", 0.78), _cand("2", 0.72)]
        status, _msg, _reason, sel, _s1, _m = decide_status(cands, self.thr)
        self.assertEqual(status, STATUS_FOUND)
        self.assertEqual([c.nm_id for c in sel], ["1"])

    def test_dominant_margin_above_low_threshold_returns_found(self) -> None:
        cands = [_cand("1", 0.66), _cand("2", 0.45)]
        status, _msg, reason, sel, _s1, _m = decide_status(cands, self.thr)
        self.assertEqual(status, STATUS_FOUND)
        self.assertEqual([c.nm_id for c in sel], ["1"])
        self.assertIn("отрыв", reason)

    def test_close_candidates_return_ambiguous_max_three(self) -> None:
        cands = [_cand("1", 0.79), _cand("2", 0.78), _cand("3", 0.76), _cand("4", 0.75)]
        status, _msg, _reason, sel, _s1, _m = decide_status(cands, self.thr, max_candidates=3)
        self.assertEqual(status, STATUS_AMBIGUOUS)
        self.assertEqual(len(sel), 3)
        self.assertEqual([c.nm_id for c in sel], ["1", "2", "3"])

    def test_cluttered_photo_rescued_by_margin_to_ambiguous(self) -> None:
        # Кейс Eoka: скор ниже t_low (0.554 < 0.64), но сильный отрыв от #2 (0.059 >= 0.04)
        cands = [_cand("397128462", 0.5539), _cand("1244736357", 0.4950), _cand("1110736091", 0.4700)]
        status, _msg, reason, sel, _s1, _m = decide_status(cands, self.thr)
        self.assertEqual(status, STATUS_AMBIGUOUS)
        self.assertEqual(sel[0].nm_id, "397128462")
        self.assertIn("Сложный фон", reason)


if __name__ == "__main__":
    unittest.main()
