"""Comprehensive tests for Phase 1 (v0.2.0): safe cache, chunking, NLI, fixture, and reporting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pytest_semantic_assert.assertions import _suggest_action
from pytest_semantic_assert.backends.base import NLIScores
from pytest_semantic_assert.backends.nli import (
    CallableNLIBackend,
    CrossEncoderNLIBackend,
    _extract_nli_probs,
)
from pytest_semantic_assert.cache import EmbeddingCache, VerdictCache
from pytest_semantic_assert.chunking import chunk_text, estimate_tokens, exceeds_token_window
from pytest_semantic_assert.config import Configuration
from pytest_semantic_assert.embeddings import EmbeddingManager
from pytest_semantic_assert.exceptions import BudgetExceededError, ThresholdFloorError
from pytest_semantic_assert.plugin import SemanticFixture
from pytest_semantic_assert.reporting import AssertionRecord, SemanticReporter


class _DeterministicWordBackend:
    """Fast deterministic bag-of-keywords embedding backend for unit tests."""

    VOCAB = [
        "refund",
        "approved",
        "denied",
        "policy",
        "weather",
        "sunny",
        "secret",
        "password",
        "hello",
        "goodbye",
        "manager",
        "order",
    ]

    @property
    def model_name(self) -> str:
        return "deterministic-test-embed"

    def encode(self, texts: list[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for text in texts:
            lower = text.lower()
            vec = np.array(
                [1.0 if word in lower else 0.0 for word in self.VOCAB] + [0.05],
                dtype=np.float32,
            )
            out.append(vec)
        return out


class TestSafeCacheAndVerdictCache:
    """Verify safe .npy embedding cache (no pickle) and SQLite WAL VerdictCache."""

    def test_embedding_cache_writes_npy_not_pkl(self, tmp_path: Path) -> None:
        cache = EmbeddingCache(cache_dir=str(tmp_path), enabled=True)
        vec = np.array([0.25, 0.5, 0.75], dtype=np.float32)
        cache.set("hello world", "mini-model", vec)

        npy_files = list(tmp_path.glob("*.npy"))
        pkl_files = list(tmp_path.glob("*.pkl"))
        assert len(npy_files) == 1
        assert len(pkl_files) == 0

        loaded = cache.get("hello world", "mini-model")
        assert loaded is not None
        np.testing.assert_array_equal(loaded, vec)

    def test_corrupted_npy_returns_none(self, tmp_path: Path) -> None:
        cache = EmbeddingCache(cache_dir=str(tmp_path), enabled=True)
        key = cache._cache_key("broken", "model")
        (tmp_path / f"{key}.npy").write_bytes(b"not a valid numpy file")
        assert cache.get("broken", "model") is None

    def test_verdict_cache_disk_persistence_and_refresh(self, tmp_path: Path) -> None:
        vc1 = VerdictCache(cache_dir=str(tmp_path), enabled=True)
        payload = {"model": "nli-xsmall", "premise": "Refund approved", "hypothesis": "Refund ok"}
        vc1.set("nli", payload, {"entailment": 0.95, "neutral": 0.04, "contradiction": 0.01})

        vc2 = VerdictCache(cache_dir=str(tmp_path), enabled=True)
        loaded = vc2.get("nli", payload)
        assert loaded is not None
        assert loaded["entailment"] == 0.95

        vc_refresh = VerdictCache(cache_dir=str(tmp_path), enabled=True, refresh=True)
        assert vc_refresh.get("nli", payload) is None


class TestChunkingAndContainment:
    """Verify sentence-aware chunking prevents silent 256-token truncation."""

    def test_chunk_text_splits_long_document_with_overlap(self) -> None:
        sentences = [f"Sentence number {i} discusses routine status updates." for i in range(60)]
        sentences[45] = "CRITICAL FACT: Refund approved for order #9981."
        long_doc = " ".join(sentences)

        assert exceeds_token_window(long_doc, max_tokens=256)
        assert estimate_tokens(long_doc) > 256

        chunks = chunk_text(long_doc, max_words=80, overlap_words=15)
        assert len(chunks) >= 4
        assert any("order #9981" in c for c in chunks)

    def test_assert_contains_finds_buried_fact_past_token_limit(self) -> None:
        cfg = Configuration(cache_dir="memory", chunk_size=50, chunk_overlap=10)
        manager = EmbeddingManager(cfg, backend=_DeterministicWordBackend())
        reporter = SemanticReporter()
        nli = CallableNLIBackend(lambda p, h: (0.9, 0.05, 0.05))
        sem = SemanticFixture(cfg, manager, nli, reporter, test_id="test_buried_fact")

        filler = " ".join(["This paragraph is routine background information."] * 40)
        long_agent_output = f"{filler} The refund for your order was approved by the manager."

        score = sem.assert_contains(
            long_agent_output,
            "Your order refund has been approved by manager",
            threshold=0.80,
        )
        assert score >= 0.80
        assert reporter.records[-1].details["num_chunks"] >= 2

    def test_assert_contains_failure_shows_closest_passage(self) -> None:
        cfg = Configuration(cache_dir="memory", chunk_size=30, chunk_overlap=5)
        manager = EmbeddingManager(cfg, backend=_DeterministicWordBackend())
        reporter = SemanticReporter()
        nli = CallableNLIBackend(lambda p, h: (0.1, 0.8, 0.1))
        sem = SemanticFixture(cfg, manager, nli, reporter, test_id="test_missing_fact")

        with pytest.raises(AssertionError, match="Closest Passage"):
            sem.assert_contains(
                "Today the weather is sunny and pleasant outside.",
                "Your refund was approved by the manager",
                threshold=0.85,
            )


class TestLocalNLIAndNegationSafety:
    """Verify local NLI entailment, non-contradiction, and negation guard."""

    def test_extract_nli_probs_respects_id2label(self) -> None:
        entail, neutral, contra = _extract_nli_probs(
            [4.0, 0.0, 0.0],
            id2label={0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"},
        )
        assert entail > 0.9
        assert contra < 0.05

    def test_nli_catches_negation_despite_high_embedding_similarity(self) -> None:
        cfg = Configuration(cache_dir="memory")
        manager = EmbeddingManager(cfg, backend=_DeterministicWordBackend())
        reporter = SemanticReporter()

        def mock_nli(premise: str, hypothesis: str) -> NLIScores:
            if ("not" in premise.lower()) != ("not" in hypothesis.lower()):
                return NLIScores(
                    entailment=0.02, neutral=0.03, contradiction=0.95, model="mock-nli"
                )
            return NLIScores(entailment=0.94, neutral=0.04, contradiction=0.02, model="mock-nli")

        sem = SemanticFixture(cfg, manager, CallableNLIBackend(mock_nli), reporter, "test_neg")

        # Pure embeddings score these identically (same keywords), so check_contradiction catches it!
        with pytest.raises(AssertionError, match="Semantic contradiction detected"):
            sem.assert_similar(
                "Your refund was NOT approved for this order",
                "Your refund was approved for this order",
                threshold=0.80,
                check_contradiction=True,
            )

        # assert_entails fails on negation, passes on aligned claim
        with pytest.raises(AssertionError, match="NLI entailment check failed"):
            sem.assert_entails("Your refund was NOT approved", "Your refund was approved")

        score = sem.assert_entails("Your refund was approved", "Your refund was approved")
        assert score >= 0.70

        # assert_not_contradicts fails on opposite statement
        with pytest.raises(AssertionError, match="NLI contradiction detected"):
            sem.assert_not_contradicts(
                "Your refund was NOT approved",
                "Your refund was approved",
            )

    def test_assert_different_rejects_forbidden_overlap(self) -> None:
        cfg = Configuration(cache_dir="memory")
        manager = EmbeddingManager(cfg, backend=_DeterministicWordBackend())
        reporter = SemanticReporter()
        nli = CallableNLIBackend(lambda p, h: (0.1, 0.8, 0.1))
        sem = SemanticFixture(cfg, manager, nli, reporter, "test_diff")

        # Distinct topics pass
        sem.assert_different(
            "The weather is sunny today", "Secret password leaked", max_similarity=0.5
        )

        # Forbidden topic fails
        with pytest.raises(AssertionError, match="too semantically similar"):
            sem.assert_different(
                "Here is the secret password", "secret password", max_similarity=0.5
            )

    def test_cross_encoder_nli_caches_verdicts(self, tmp_path: Path) -> None:
        vcache = VerdictCache(cache_dir=str(tmp_path), enabled=True)
        backend = CrossEncoderNLIBackend(model_name="mock-nli-model", cache=vcache)

        calls = 0

        class _FakeCE:
            class _Inner:
                class _Cfg:
                    id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}

                config = _Cfg()

            model = _Inner()

            def predict(self, pairs: list[tuple[str, str]]) -> list[list[float]]:
                nonlocal calls
                calls += 1
                return [[-2.0, 4.0, -1.0]]

        backend._model = _FakeCE()
        backend._loaded = True

        res1 = backend.predict("All users were notified", "Alice was notified")
        res2 = backend.predict("All users were notified", "Alice was notified")
        assert calls == 1
        assert res1.cache_hit is False
        assert res2.cache_hit is True
        assert res1.entailment > 0.9


class TestReportingGuardrailsAndAntiRewardHacking:
    """Verify telemetry, JSON export, threshold floor, budget cap, and anti-reward-hacking."""

    def test_anti_reward_hacking_suggestion_never_tells_agent_to_lower_threshold(self) -> None:
        suggestion = _suggest_action(0.79, 0.85)
        assert "nearly similar" in suggestion
        assert "lowering threshold" not in suggestion.lower()
        assert "lower threshold" not in suggestion.lower()

    def test_threshold_floor_enforced(self) -> None:
        cfg = Configuration(cache_dir="memory", min_threshold=0.80)
        manager = EmbeddingManager(cfg, backend=_DeterministicWordBackend())
        reporter = SemanticReporter()
        nli = CallableNLIBackend(lambda p, h: (0.9, 0.05, 0.05))
        sem = SemanticFixture(cfg, manager, nli, reporter, "test_floor")

        with pytest.raises(ThresholdFloorError, match="below the configured minimum floor"):
            sem.assert_similar("Hello world", "Hello world", threshold=0.50)

    def test_reporter_summary_json_and_budget_cap(self, tmp_path: Path) -> None:
        reporter = SemanticReporter(max_cost_usd=0.05)
        reporter.record(
            AssertionRecord(
                test_id="test_a",
                assertion_type="assert_semantically_similar",
                tier="local_embedding",
                passed=True,
                score=0.92,
                threshold=0.85,
                model="all-MiniLM-L6-v2",
                latency_ms=4.2,
                cache_hit=True,
                cost_usd=0.0,
            )
        )
        reporter.record(
            AssertionRecord(
                test_id="test_b",
                assertion_type="expect",
                tier="jev",
                passed=True,
                score=0.96,
                threshold=0.80,
                model="jev-1.13",
                latency_ms=120.0,
                cache_hit=False,
                cost_usd=0.02,
            )
        )

        summary = reporter.summary()
        assert summary["total_assertions"] == 2
        assert summary["pass_rate"] == 1.0
        assert summary["cache_hit_rate"] == 0.5
        assert summary["by_tier"]["jev"] == 1

        text = reporter.format_terminal_summary()
        assert "Assertions: 2" in text
        assert "jev=1" in text

        json_path = tmp_path / "semantic-report.json"
        reporter.write_json_report(json_path)
        parsed = json.loads(json_path.read_text(encoding="utf-8"))
        assert parsed["summary"]["total_assertions"] == 2
        assert len(parsed["assertions"]) == 2

        with pytest.raises(BudgetExceededError):
            reporter.record(
                AssertionRecord(
                    test_id="test_c",
                    assertion_type="assert_rubric",
                    tier="llm",
                    passed=True,
                    cost_usd=0.05,
                )
            )

    def test_semantic_fixture_injected_by_pytest(self, semantic: SemanticFixture) -> None:
        assert semantic.__class__.__name__ == "SemanticFixture"
        assert "test_semantic_fixture_injected_by_pytest" in semantic.test_id
        assert callable(semantic.assert_similar)
        assert callable(semantic.assert_contains)
        assert callable(semantic.assert_entails)
