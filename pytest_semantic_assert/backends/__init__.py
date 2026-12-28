"""Pluggable evaluation backends (Embeddings, Local NLI, System One / Jev, LLM Judge)."""

from pytest_semantic_assert.backends.base import (
    EmbeddingBackend,
    NLIBackend,
    NLIScores,
)
from pytest_semantic_assert.backends.nli import (
    CallableNLIBackend,
    CrossEncoderNLIBackend,
)

__all__ = [
    "EmbeddingBackend",
    "NLIBackend",
    "NLIScores",
    "CallableNLIBackend",
    "CrossEncoderNLIBackend",
]
