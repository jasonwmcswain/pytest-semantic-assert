"""Embedding cache (.npy, allow_pickle=False) and SQLite multi-tier verdict cache."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from filelock import FileLock, Timeout


class EmbeddingCache:
    """File-based or in-memory cache for embeddings using safe NumPy .npy storage."""

    def __init__(self, cache_dir: str, enabled: bool = True, refresh: bool = False) -> None:
        """Initialize embedding cache.

        Args:
            cache_dir: Directory path for cache storage or "memory" for in-memory mode.
            enabled: Whether caching is enabled (default: True).
            refresh: If True, bypass reads and overwrite cached entries.
        """
        self.enabled = enabled
        self.refresh = refresh
        self.cache_dir_str = cache_dir
        self.is_memory_mode = cache_dir.lower() == "memory"

        if self.is_memory_mode:
            self.memory_cache: dict[str, npt.NDArray[np.float32]] = {}
            self.cache_dir: Path | None = None
            self.lock_file: Path | None = None
        else:
            self.memory_cache = {}
            self.cache_dir = Path(cache_dir)
            self.lock_file = self.cache_dir / ".lock"

            if self.enabled:
                self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(self, text: str, model_name: str) -> str:
        """Generate cache key from text and model name.

        Args:
            text: Input text.
            model_name: Name of the embedding model.

        Returns:
            Hash-based cache key (first 16 characters of SHA256 hash).
        """
        combined = f"{text}::{model_name}"
        hash_obj = hashlib.sha256(combined.encode("utf-8"))
        return hash_obj.hexdigest()[:16]

    def get(self, text: str, model_name: str) -> npt.NDArray[np.float32] | None:
        """Retrieve cached embedding if available.

        Args:
            text: Input text.
            model_name: Name of the embedding model.

        Returns:
            Cached float32 embedding array or None if not found/corrupted.
        """
        if not self.enabled or self.refresh:
            return None

        key = self._cache_key(text, model_name)

        if self.is_memory_mode:
            return self.memory_cache.get(key)

        if self.cache_dir is None:
            return None

        cache_file = self.cache_dir / f"{key}.npy"
        if cache_file.exists():
            try:
                loaded = np.load(cache_file, allow_pickle=False)
                return np.asarray(loaded, dtype=np.float32)
            except Exception:
                # Ignore corrupted cache entries and recompute
                return None

        return None

    def set(self, text: str, model_name: str, embedding: npt.NDArray[np.float32]) -> None:
        """Store embedding in cache.

        Args:
            text: Input text.
            model_name: Name of the embedding model.
            embedding: Embedding vector to cache.
        """
        if not self.enabled:
            return

        key = self._cache_key(text, model_name)
        arr = np.asarray(embedding, dtype=np.float32)

        if self.is_memory_mode:
            self.memory_cache[key] = arr
            return

        self._lock_and_write(key, arr)

    def _lock_and_write(self, key: str, embedding: npt.NDArray[np.float32]) -> None:
        """Write embedding to disk safely using NumPy binary format and file locking."""
        if self.cache_dir is None or self.lock_file is None:
            return

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / f"{key}.npy"
        lock = FileLock(str(self.lock_file), timeout=5)

        try:
            with lock:
                if cache_file.exists() and not self.refresh:
                    return

                unique_suffix = f".{os.getpid()}.{threading.get_ident()}.tmp"
                temp_file = self.cache_dir / f"{key}{unique_suffix}"
                try:
                    with open(temp_file, "wb") as f:
                        np.save(f, embedding, allow_pickle=False)
                    os.replace(temp_file, cache_file)
                finally:
                    if temp_file.exists():
                        try:
                            temp_file.unlink()
                        except OSError:
                            pass
        except Timeout:
            pass
        except Exception:
            pass


class VerdictCache:
    """Content-addressed cache for structured verdicts (NLI, Jev, LLM) backed by SQLite."""

    def __init__(self, cache_dir: str, enabled: bool = True, refresh: bool = False) -> None:
        """Initialize verdict cache.

        Args:
            cache_dir: Directory path for SQLite database or "memory" for in-memory mode.
            enabled: Whether caching is enabled.
            refresh: If True, skip cache reads and overwrite entries on write.
        """
        self.enabled = enabled
        self.refresh = refresh
        self.is_memory_mode = cache_dir.lower() == "memory"
        self._lock = threading.Lock()
        self._memory: dict[str, dict[str, Any]] = {}
        self._db_path: Path | None = None

        if not self.is_memory_mode:
            base = Path(cache_dir)
            if self.enabled:
                base.mkdir(parents=True, exist_ok=True)
            self._db_path = base / "verdicts.sqlite3"
            if self.enabled:
                self._init_db()

    def _init_db(self) -> None:
        if self._db_path is None:
            return
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS verdicts (
                    cache_key TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        assert self._db_path is not None
        return sqlite3.connect(str(self._db_path), timeout=5.0)

    @staticmethod
    def make_key(namespace: str, payload: dict[str, Any]) -> str:
        """Build a deterministic SHA256 cache key for structured verdict inputs."""
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        digest = hashlib.sha256(f"{namespace}::{canonical}".encode()).hexdigest()
        return digest

    def get(self, namespace: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Fetch a cached JSON verdict if present."""
        if not self.enabled or self.refresh:
            return None

        key = self.make_key(namespace, payload)
        if self.is_memory_mode:
            with self._lock:
                val = self._memory.get(key)
                return dict(val) if val is not None else None

        if self._db_path is None or not self._db_path.exists():
            return None

        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT payload FROM verdicts WHERE cache_key = ?", (key,)
                ).fetchone()
            if row is None:
                return None
            parsed = json.loads(row[0])
            if isinstance(parsed, dict):
                return parsed
            return None
        except Exception:
            return None

    def set(self, namespace: str, payload: dict[str, Any], value: dict[str, Any]) -> None:
        """Persist a JSON verdict."""
        if not self.enabled:
            return

        key = self.make_key(namespace, payload)
        if self.is_memory_mode:
            with self._lock:
                self._memory[key] = dict(value)
            return

        if self._db_path is None:
            return

        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()
            serialized = json.dumps(value, sort_keys=True, ensure_ascii=False)
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO verdicts (cache_key, namespace, payload) VALUES (?, ?, ?)",
                    (key, namespace, serialized),
                )
                conn.commit()
        except Exception:
            pass
