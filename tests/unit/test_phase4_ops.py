"""Comprehensive Phase 4 (v0.5.0) tests: snapshots, drift detection, calibration, and pluggable backends."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pytest_semantic_assert import (
    CallableEmbeddingBackend,
    SemanticSnapshot,
    calibrate_thresholds,
)
from pytest_semantic_assert.backends.base import NLIScores
from pytest_semantic_assert.backends.embeddings import (
    FastEmbedONNXBackend,
    resolve_embedding_backend,
)
from pytest_semantic_assert.backends.nli import CallableNLIBackend
from pytest_semantic_assert.config import Configuration
from pytest_semantic_assert.embeddings import EmbeddingManager
from pytest_semantic_assert.exceptions import BackendUnavailableError
from pytest_semantic_assert.plugin import SemanticFixture
from pytest_semantic_assert.reporting import SemanticReporter


def _make_keyword_backend() -> CallableEmbeddingBackend:
    vocab = [
        "refund",
        "approved",
        "order",
        "policy",
        "weather",
        "sunny",
        "rain",
        "storm",
        "hello",
        "goodbye",
    ]

    def _encode(texts: list[str]) -> list[np.ndarray]:
        return [
            np.array([1.0 if w in t.lower() else 0.0 for w in vocab] + [0.05], dtype=np.float32)
            for t in texts
        ]

    return CallableEmbeddingBackend(_encode, model_name="callable-keyword-v1")


def _make_semantic_fixture(tmp_path: Path) -> SemanticFixture:
    cfg = Configuration(cache_dir=str(tmp_path / "cache"), threshold=0.80)
    manager = EmbeddingManager(cfg, backend=_make_keyword_backend())
    nli = CallableNLIBackend(lambda p, h: NLIScores(0.9, 0.05, 0.05, model="mock-nli"))
    return SemanticFixture(
        config=cfg,
        embedding_manager=manager,
        nli_backend=nli,
        reporter=SemanticReporter(),
        test_id="test_phase4",
    )


class TestSemanticSnapshotsAndDrift:
    """Verify golden snapshot lifecycle: create, match, drift failure, and update."""

    def test_snapshot_create_match_drift_and_update(self, tmp_path: Path) -> None:
        sem = _make_semantic_fixture(tmp_path)
        snap_dir = tmp_path / "__semantic_snapshots__"

        snap = SemanticSnapshot(snap_dir, "test_refund_reply", sem, default_max_drift=0.05)

        # 1. First run creates golden snapshot and returns 1.0
        s1 = snap.assert_match("Your order refund is approved under policy", name="greeting")
        assert s1 == 1.0
        assert snap.snapshot_file.exists()

        # 2. Semantically identical rerun passes within drift budget
        s2 = snap.assert_match("Order refund approved per policy", name="greeting")
        assert s2 >= 0.95

        # 3. Drifted response exceeds max_drift even if above a lenient threshold
        with pytest.raises(AssertionError, match="Semantic snapshot drift exceeded"):
            snap.assert_match(
                "Order refund approved and weather is sunny rain storm",
                name="greeting",
                threshold=0.50,
                max_drift=0.05,
            )

        # 4. Intentional update refreshes golden snapshot cleanly
        updater = SemanticSnapshot(snap_dir, "test_refund_reply", sem, update=True)
        s3 = updater.assert_match("Weather is sunny today", name="greeting")
        assert s3 == 1.0

        # Subsequent match now compares against the newly updated golden
        s4 = snap.assert_match("Sunny weather today", name="greeting")
        assert s4 >= 0.95


class TestThresholdCalibration:
    """Verify calibrate_thresholds on both separable and overlapping distributions."""

    def test_calibrate_separable_pairs(self) -> None:
        cfg = Configuration(cache_dir="memory")
        manager = EmbeddingManager(cfg, backend=_make_keyword_backend())

        positives = [
            ("Your order refund is approved under policy", "Order refund approved policy"),
            ("The weather is sunny today", "Sunny weather forecast"),
        ]
        negatives = [
            ("Your order refund is approved", "Storm and rain weather"),
            ("Hello friend", "Goodbye forever"),
        ]

        report = calibrate_thresholds(positives, negatives, embedding_manager=manager)
        assert report.separation_margin > 0
        assert report.accuracy_at_recommended == 1.0
        assert report.negative_max < report.recommended_threshold < report.positive_min
        assert "Calibration Report" in report.format_summary()

    def test_calibrate_overlapping_pairs_sweeps_optimal_cutoff(self) -> None:
        cfg = Configuration(cache_dir="memory")
        manager = EmbeddingManager(cfg, backend=_make_keyword_backend())

        positives = [
            ("Order refund approved", "Order refund policy"),
            ("Hello world", "Weather sunny"),  # deliberately noisy positive
        ]
        negatives = [
            ("Order refund approved", "Order refund policy rain"),  # overlapping negative
            ("Hello friend", "Storm weather"),
        ]

        report = calibrate_thresholds(positives, negatives, embedding_manager=manager)
        assert 0.0 <= report.recommended_threshold <= 1.0
        assert 0.5 <= report.accuracy_at_recommended <= 1.0
        assert report.uncertain_band[0] <= report.uncertain_band[1]


class TestPluggableEmbeddingBackends:
    """Verify zero-PyTorch callable backend and optional ONNX (fastembed) backend resolution."""

    def test_callable_embedding_backend_works_without_sentence_transformers(self) -> None:
        backend = _make_keyword_backend()
        cfg = Configuration(cache_dir="memory")
        manager = EmbeddingManager(cfg, backend=backend)

        vecs, hits = manager.get_embeddings_batch(["Order refund approved", "Sunny weather"])
        assert len(vecs) == 2
        assert hits == 0
        assert manager.model is None  # SentenceTransformer never loaded!

        # Cached replay returns 2 hits
        vecs2, hits2 = manager.get_embeddings_batch(["Order refund approved", "Sunny weather"])
        assert hits2 == 2
        np.testing.assert_array_equal(vecs[0], vecs2[0])

    def test_resolve_embedding_backend_variants(self) -> None:
        assert resolve_embedding_backend("sentence-transformers", "all-MiniLM-L6-v2") is None
        onnx_backend = resolve_embedding_backend("onnx", "all-MiniLM-L6-v2")
        assert isinstance(onnx_backend, FastEmbedONNXBackend)
        assert onnx_backend.model_name == "BAAI/bge-small-en-v1.5"

        with pytest.raises(BackendUnavailableError, match="Unsupported embedding backend"):
            resolve_embedding_backend("unknown-backend", "model")

    def test_fastembed_onnx_backend_missing_dep_raises_clean_error(self) -> None:
        backend = FastEmbedONNXBackend()
        with pytest.raises(BackendUnavailableError, match="fastembed is required"):
            backend.encode(["hello world"])
