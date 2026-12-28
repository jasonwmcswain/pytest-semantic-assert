"""Threshold calibration helper for discovering model-calibrated similarity cutoffs."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from pytest_semantic_assert.config import Configuration
from pytest_semantic_assert.embeddings import EmbeddingManager
from pytest_semantic_assert.similarity import cosine_similarity


@dataclass(frozen=True)
class CalibrationReport:
    """Calibration metrics and recommended threshold / uncertain band for a model."""

    model: str
    positive_scores: list[float]
    negative_scores: list[float]
    positive_min: float
    positive_mean: float
    negative_max: float
    negative_mean: float
    separation_margin: float
    recommended_threshold: float
    uncertain_band: tuple[float, float]
    accuracy_at_recommended: float

    def format_summary(self) -> str:
        """Render a concise human-readable calibration summary."""
        return (
            f"Calibration Report (model={self.model})\n"
            f"  Positive pairs ({len(self.positive_scores)}): "
            f"min={self.positive_min:.3f}, mean={self.positive_mean:.3f}\n"
            f"  Negative pairs ({len(self.negative_scores)}): "
            f"max={self.negative_max:.3f}, mean={self.negative_mean:.3f}\n"
            f"  Separation margin: {self.separation_margin:+.3f}\n"
            f"  Recommended threshold: {self.recommended_threshold:.3f} "
            f"(accuracy: {self.accuracy_at_recommended * 100:.1f}%)\n"
            f"  Suggested tiered uncertain band: "
            f"[{self.uncertain_band[0]:.3f}, {self.uncertain_band[1]:.3f}]"
        )


def calibrate_thresholds(
    positive_pairs: list[tuple[str, str]],
    negative_pairs: list[tuple[str, str]],
    *,
    embedding_manager: EmbeddingManager | None = None,
) -> CalibrationReport:
    """Compute score distributions and optimal threshold from labeled positive/negative pairs.

    Args:
        positive_pairs: Pairs of texts that SHOULD pass semantic similarity.
        negative_pairs: Pairs of texts that SHOULD fail semantic similarity.
        embedding_manager: Optional EmbeddingManager (defaults to standard local configuration).

    Returns:
        CalibrationReport with recommended threshold and tiered escalation uncertain band.
    """
    if not positive_pairs or not negative_pairs:
        raise ValueError("Both positive_pairs and negative_pairs must be non-empty")

    manager = embedding_manager or EmbeddingManager(Configuration(cache_dir="memory"))

    all_texts: list[str] = []
    for a, b in positive_pairs + negative_pairs:
        all_texts.append(a)
        all_texts.append(b)
    embeddings, _ = manager.get_embeddings_batch(all_texts)

    pos_scores: list[float] = []
    idx = 0
    for _ in positive_pairs:
        pos_scores.append(cosine_similarity(embeddings[idx], embeddings[idx + 1]))
        idx += 2

    neg_scores: list[float] = []
    for _ in negative_pairs:
        neg_scores.append(cosine_similarity(embeddings[idx], embeddings[idx + 1]))
        idx += 2

    pos_min = min(pos_scores)
    pos_mean = statistics.mean(pos_scores)
    neg_max = max(neg_scores)
    neg_mean = statistics.mean(neg_scores)
    margin = pos_min - neg_max

    if margin > 0:
        # Cleanly separable: place threshold at midpoint between hardest positive and hardest negative
        best_threshold = (pos_min + neg_max) / 2.0
        best_acc = 1.0
        uncertain_low = max(0.0, neg_max)
        uncertain_high = min(1.0, pos_min)
    else:
        # Overlapping distributions: sweep candidate midpoints to maximize classification accuracy
        candidates = sorted(set(pos_scores + neg_scores))
        sweep_points = [0.5]
        for i in range(len(candidates) - 1):
            sweep_points.append((candidates[i] + candidates[i + 1]) / 2.0)

        best_threshold = 0.5
        best_acc = -1.0
        total = len(pos_scores) + len(neg_scores)
        for cand in sweep_points:
            correct = sum(1 for s in pos_scores if s >= cand) + sum(
                1 for s in neg_scores if s < cand
            )
            acc = correct / total
            if acc > best_acc:
                best_acc = acc
                best_threshold = cand

        uncertain_low = max(0.0, min(pos_min, best_threshold - 0.10))
        uncertain_high = min(1.0, max(neg_max, best_threshold + 0.10))

    return CalibrationReport(
        model=manager.active_model_name,
        positive_scores=pos_scores,
        negative_scores=neg_scores,
        positive_min=pos_min,
        positive_mean=pos_mean,
        negative_max=neg_max,
        negative_mean=neg_mean,
        separation_margin=margin,
        recommended_threshold=round(best_threshold, 4),
        uncertain_band=(round(uncertain_low, 4), round(uncertain_high, 4)),
        accuracy_at_recommended=round(best_acc, 4),
    )
