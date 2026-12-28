"""Pluggable embedding backends: Callable, lightweight ONNX (FastEmbed), and SentenceTransformer."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import numpy.typing as npt

from pytest_semantic_assert.backends.base import EmbeddingBackend
from pytest_semantic_assert.exceptions import BackendUnavailableError


class CallableEmbeddingBackend:
    """Zero-dependency embedding backend wrapping any user-supplied callable."""

    def __init__(
        self,
        fn: Callable[[list[str]], list[npt.NDArray[np.float32]] | npt.NDArray[np.float32]],
        model_name: str = "custom-embedding",
    ) -> None:
        self._fn = fn
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def encode(self, texts: list[str]) -> list[npt.NDArray[np.float32]]:
        if not texts:
            return []
        raw = self._fn(texts)
        if isinstance(raw, np.ndarray):
            if raw.ndim == 1:
                return [np.asarray(raw, dtype=np.float32)]
            return [np.asarray(raw[i], dtype=np.float32) for i in range(raw.shape[0])]
        return [np.asarray(vec, dtype=np.float32) for vec in raw]


class FastEmbedONNXBackend:
    """Lightweight ONNX embedding backend powered by fastembed (no PyTorch required)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self._model_name = model_name
        self._model: Any = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
        except ImportError as exc:
            raise BackendUnavailableError(
                "onnx",
                "fastembed is required for lightweight ONNX embeddings. "
                "Install with: pip install pytest-semantic-assert[onnx]",
            ) from exc
        self._model = TextEmbedding(model_name=self._model_name)
        return self._model

    def encode(self, texts: list[str]) -> list[npt.NDArray[np.float32]]:
        if not texts:
            return []
        model = self._load()
        return [np.asarray(vec, dtype=np.float32) for vec in model.embed(texts)]


class SentenceTransformerBackend:
    """Embedding backend backed by sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._model_name = model_name
        self._model: Any = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise BackendUnavailableError(
                "sentence-transformers",
                "sentence-transformers is not installed.",
            ) from exc
        self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(self, texts: list[str]) -> list[npt.NDArray[np.float32]]:
        if not texts:
            return []
        model = self._load()
        raw = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            return [arr]
        return [np.asarray(arr[i], dtype=np.float32) for i in range(arr.shape[0])]


def resolve_embedding_backend(backend_name: str, model_name: str) -> EmbeddingBackend | None:
    """Resolve an optional embedding backend by configured name.

    Returns None for the default 'sentence-transformers' path so EmbeddingManager
    keeps using its built-in SentenceTransformer retry loader seamlessly.
    """
    normalized = backend_name.strip().lower()
    if normalized in ("", "sentence-transformers", "sbert"):
        return None
    if normalized in ("onnx", "fastembed"):
        resolved_model = (
            "BAAI/bge-small-en-v1.5" if model_name == "all-MiniLM-L6-v2" else model_name
        )
        return FastEmbedONNXBackend(model_name=resolved_model)
    raise BackendUnavailableError(
        normalized,
        f"Unsupported embedding backend '{backend_name}'. Use 'sentence-transformers' or 'onnx'.",
    )
