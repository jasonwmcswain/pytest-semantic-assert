"""Base protocols and data models for pluggable evaluation backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class NLIScores:
    """Normalized Natural Language Inference probabilities for (premise, hypothesis)."""

    entailment: float
    neutral: float
    contradiction: float
    model: str = ""
    cache_hit: bool = False


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Protocol for pluggable text embedding backends."""

    @property
    def model_name(self) -> str:
        """Identifier of the underlying embedding model."""
        ...

    def encode(self, texts: list[str]) -> list[npt.NDArray[np.float32]]:
        """Encode a batch of texts into float32 embedding vectors."""
        ...


@runtime_checkable
class NLIBackend(Protocol):
    """Protocol for Natural Language Inference (entailment / contradiction) backends."""

    @property
    def model_name(self) -> str:
        """Identifier of the underlying NLI model."""
        ...

    def predict(self, premise: str, hypothesis: str) -> NLIScores:
        """Score entailment, neutral, and contradiction probabilities."""
        ...
