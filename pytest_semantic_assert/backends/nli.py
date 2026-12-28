"""Local Natural Language Inference (NLI) backends for entailment and contradiction checks."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

from pytest_semantic_assert.backends.base import NLIScores
from pytest_semantic_assert.cache import VerdictCache
from pytest_semantic_assert.exceptions import BackendUnavailableError, ModelLoadError


def _softmax(values: list[float]) -> list[float]:
    """Compute numerically stable softmax probabilities."""
    if not values:
        return []
    max_val = max(values)
    exps = [math.exp(v - max_val) for v in values]
    total = sum(exps)
    if total == 0.0:
        return [1.0 / len(values)] * len(values)
    return [e / total for e in exps]


def _extract_nli_probs(
    raw_scores: list[float], id2label: dict[int, str] | None
) -> tuple[float, float, float]:
    """Map raw logits/scores to (entailment, neutral, contradiction) probabilities."""
    if len(raw_scores) < 3:
        raise ValueError(
            f"Expected 3 NLI logits (contradiction/entailment/neutral), got {len(raw_scores)}"
        )

    probs = _softmax(raw_scores[:3])

    # Default HuggingFace CrossEncoder DeBERTa/MiniLM order:
    # 0=contradiction, 1=entailment, 2=neutral
    idx_entail = 1
    idx_neutral = 2
    idx_contra = 0

    if id2label:
        normalized = {int(k): str(v).lower() for k, v in id2label.items()}
        for idx, label in normalized.items():
            if "entail" in label:
                idx_entail = idx
            elif "contra" in label:
                idx_contra = idx
            elif "neutral" in label:
                idx_neutral = idx

    return probs[idx_entail], probs[idx_neutral], probs[idx_contra]


class CallableNLIBackend:
    """Adapter allowing any user-supplied callable to act as an NLI backend."""

    def __init__(
        self,
        fn: Callable[[str, str], NLIScores | tuple[float, float, float]],
        model_name: str = "custom-nli",
    ) -> None:
        self._fn = fn
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def predict(self, premise: str, hypothesis: str) -> NLIScores:
        result = self._fn(premise, hypothesis)
        if isinstance(result, NLIScores):
            return result
        entail, neutral, contra = result
        return NLIScores(
            entailment=float(entail),
            neutral=float(neutral),
            contradiction=float(contra),
            model=self._model_name,
            cache_hit=False,
        )


class CrossEncoderNLIBackend:
    """Local NLI backend powered by sentence-transformers CrossEncoder with caching."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-xsmall",
        cache: VerdictCache | None = None,
    ) -> None:
        self._model_name = model_name
        self._cache = cache
        self._model: Any = None
        self._loaded = False

    @property
    def model_name(self) -> str:
        return self._model_name

    def _load_model(self) -> Any:
        if self._loaded and self._model is not None:
            return self._model

        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise BackendUnavailableError(
                "nli",
                "sentence-transformers is required for local NLI. "
                "Install with: pip install pytest-semantic-assert[nli]",
            ) from exc

        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                self._model = CrossEncoder(self._model_name)
                self._loaded = True
                return self._model
            except Exception as exc:
                last_err = exc
                if attempt < 3:
                    time.sleep(2 ** (attempt - 1))

        raise ModelLoadError(self._model_name, attempts=3) from last_err

    def predict(self, premise: str, hypothesis: str) -> NLIScores:
        """Predict NLI probabilities for (premise, hypothesis) with caching."""
        clean_premise = premise.strip()
        clean_hypothesis = hypothesis.strip()

        cache_payload = {
            "model": self._model_name,
            "premise": clean_premise,
            "hypothesis": clean_hypothesis,
        }
        if self._cache is not None:
            cached = self._cache.get("nli", cache_payload)
            if cached is not None:
                return NLIScores(
                    entailment=float(cached["entailment"]),
                    neutral=float(cached["neutral"]),
                    contradiction=float(cached["contradiction"]),
                    model=self._model_name,
                    cache_hit=True,
                )

        model = self._load_model()
        raw = model.predict([(clean_premise, clean_hypothesis)])
        scores_row = raw[0].tolist() if hasattr(raw[0], "tolist") else list(raw[0])

        id2label: dict[int, str] | None = None
        model_cfg = getattr(getattr(model, "model", None), "config", None)
        if model_cfg is not None and hasattr(model_cfg, "id2label"):
            raw_map = model_cfg.id2label
            if isinstance(raw_map, dict):
                id2label = {int(k): str(v) for k, v in raw_map.items()}

        entail, neutral, contra = _extract_nli_probs([float(x) for x in scores_row], id2label)

        if self._cache is not None:
            self._cache.set(
                "nli",
                cache_payload,
                {
                    "entailment": entail,
                    "neutral": neutral,
                    "contradiction": contra,
                },
            )

        return NLIScores(
            entailment=entail,
            neutral=neutral,
            contradiction=contra,
            model=self._model_name,
            cache_hit=False,
        )
