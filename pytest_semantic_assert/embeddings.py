"""Embedding model management with lazy loading, batch encoding, and retry logic."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import numpy.typing as npt

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - optional when using non-PyTorch backends
    SentenceTransformer = None

from pytest_semantic_assert.backends.base import EmbeddingBackend
from pytest_semantic_assert.cache import EmbeddingCache
from pytest_semantic_assert.chunking import chunk_text
from pytest_semantic_assert.config import Configuration
from pytest_semantic_assert.exceptions import (
    BackendUnavailableError,
    ModelLoadError,
    TextTooLongError,
    TextTooShortError,
)


class EmbeddingManager:
    """Manages embedding model lifecycle, batch encoding, chunking, and caching."""

    def __init__(
        self,
        config: Configuration,
        backend: EmbeddingBackend | None = None,
    ) -> None:
        """Initialize embedding manager.

        Args:
            config: Plugin configuration.
            backend: Optional pluggable EmbeddingBackend overriding SentenceTransformer.
        """
        self.config = config
        self.backend = backend
        self.model: Any = None
        self.model_loaded = False
        self.cache = EmbeddingCache(
            cache_dir=config.cache_dir,
            enabled=config.cache_enabled,
            refresh=config.refresh_cache,
        )

    @property
    def active_model_name(self) -> str:
        """Return the model identifier used for cache keys and reporting."""
        if self.backend is not None:
            return self.backend.model_name
        return self.config.model_name

    def _validate_text(self, text: str) -> str:
        """Strip and validate text length against configured bounds."""
        cleaned = text.strip()
        if len(cleaned) < 3:
            raise TextTooShortError(len(cleaned), min_length=3)
        if len(cleaned) > self.config.max_length:
            raise TextTooLongError(len(cleaned), self.config.max_length)
        return cleaned

    def get_embedding_with_meta(self, text: str) -> tuple[npt.NDArray[np.float32], bool]:
        """Get embedding for text along with cache-hit metadata.

        Returns:
            Tuple of (embedding_vector, cache_hit).
        """
        cleaned = self._validate_text(text)
        model_id = self.active_model_name

        cached = self.cache.get(cleaned, model_id)
        if cached is not None:
            return cached, True

        if self.backend is not None:
            embedding = np.asarray(self.backend.encode([cleaned])[0], dtype=np.float32)
        else:
            if not self.model_loaded:
                self.load_model()
            assert self.model is not None
            raw = self.model.encode(cleaned, convert_to_numpy=True, show_progress_bar=False)
            embedding = np.asarray(raw, dtype=np.float32)

        self.cache.set(cleaned, model_id, embedding)
        return embedding, False

    def get_embedding(self, text: str) -> npt.NDArray[np.float32]:
        """Get embedding for text (cached or computed).

        Args:
            text: Input text to embed.

        Returns:
            Embedding vector (384-dimensional for all-MiniLM-L6-v2).

        Raises:
            TextTooShortError: If text is too short (<3 characters).
            TextTooLongError: If text exceeds max_length.
            ModelLoadError: If model fails to load.
        """
        embedding, _ = self.get_embedding_with_meta(text)
        return embedding

    def get_embeddings_batch(
        self, texts: list[str]
    ) -> tuple[list[npt.NDArray[np.float32]], int]:
        """Get embeddings for a batch of texts, encoding only cache misses in one pass.

        Args:
            texts: List of input texts.

        Returns:
            Tuple of (embeddings_in_input_order, cache_hit_count).
        """
        if not texts:
            return [], 0

        cleaned_texts = [self._validate_text(t) for t in texts]
        model_id = self.active_model_name

        results: list[npt.NDArray[np.float32] | None] = [None] * len(cleaned_texts)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []
        hits = 0

        # Deduplicate uncached texts within the same batch
        seen_uncached: dict[str, list[int]] = {}
        for idx, text in enumerate(cleaned_texts):
            cached = self.cache.get(text, model_id)
            if cached is not None:
                results[idx] = cached
                hits += 1
            else:
                if text not in seen_uncached:
                    seen_uncached[text] = [idx]
                    uncached_texts.append(text)
                    uncached_indices.append(idx)
                else:
                    seen_uncached[text].append(idx)

        if uncached_texts:
            if self.backend is not None:
                computed_list = [
                    np.asarray(vec, dtype=np.float32)
                    for vec in self.backend.encode(uncached_texts)
                ]
            else:
                if not self.model_loaded:
                    self.load_model()
                assert self.model is not None
                if len(uncached_texts) == 1:
                    raw_single = self.model.encode(
                        uncached_texts[0], convert_to_numpy=True, show_progress_bar=False
                    )
                    computed_list = [np.asarray(raw_single, dtype=np.float32)]
                else:
                    raw_batch = self.model.encode(
                        uncached_texts, convert_to_numpy=True, show_progress_bar=False
                    )
                    arr_batch = np.asarray(raw_batch, dtype=np.float32)
                    if arr_batch.ndim == 1:
                        computed_list = [arr_batch]
                    else:
                        computed_list = [
                            np.asarray(arr_batch[i], dtype=np.float32)
                            for i in range(len(uncached_texts))
                        ]

            for text, vec in zip(uncached_texts, computed_list):
                self.cache.set(text, model_id, vec)
                for idx in seen_uncached[text]:
                    results[idx] = vec

        final_results: list[npt.NDArray[np.float32]] = []
        for item in results:
            assert item is not None
            final_results.append(item)
        return final_results, hits

    def get_chunk_embeddings(
        self, text: str
    ) -> tuple[list[tuple[str, npt.NDArray[np.float32]]], int]:
        """Split text into token-safe chunks and batch-embed them.

        Args:
            text: Input text (may exceed model token window).

        Returns:
            Tuple of (list of (chunk_text, embedding), cache_hits).
        """
        cleaned = self._validate_text(text)
        chunks = chunk_text(
            cleaned,
            max_words=self.config.chunk_size,
            overlap_words=self.config.chunk_overlap,
        )
        # Ensure chunks satisfy min length
        valid_chunks = [c for c in chunks if len(c.strip()) >= 3]
        if not valid_chunks:
            valid_chunks = [cleaned]
        embeddings, hits = self.get_embeddings_batch(valid_chunks)
        return list(zip(valid_chunks, embeddings)), hits

    def load_model(self) -> None:
        """Load embedding model with retry logic.

        Raises:
            BackendUnavailableError: If sentence-transformers is not installed.
            ModelLoadError: If model fails to load after 3 attempts.
        """
        if self.model_loaded and self.model is not None:
            return

        if SentenceTransformer is None:
            raise BackendUnavailableError(
                "sentence-transformers",
                "sentence-transformers is not installed. Install it or configure another "
                "embedding backend (e.g. onnx or callable).",
            )

        self.model = self._retry_download(attempts=3)
        self.model_loaded = True

    def _retry_download(self, attempts: int = 3) -> Any:
        """Retry model download with exponential backoff.

        Args:
            attempts: Number of retry attempts (default: 3).

        Returns:
            Loaded SentenceTransformer model.

        Raises:
            ModelLoadError: If all retry attempts fail.
        """
        last_error: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                model = SentenceTransformer(self.config.model_name)
                return model
            except Exception as e:
                last_error = e
                if attempt < attempts:
                    wait_time = 2 ** (attempt - 1)
                    time.sleep(wait_time)

        raise ModelLoadError(self.config.model_name, attempts) from last_error
