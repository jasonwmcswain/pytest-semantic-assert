"""Core semantic assertion functions."""

import time
from typing import Optional

import pytest

from pytest_semantic_assert.backends.base import NLIBackend
from pytest_semantic_assert.chunking import exceeds_token_window
from pytest_semantic_assert.config import Configuration
from pytest_semantic_assert.embeddings import EmbeddingManager
from pytest_semantic_assert.exceptions import ThresholdFloorError
from pytest_semantic_assert.plugin import (
    get_config,
    get_embedding_manager,
    get_nli_backend,
    get_reporter,
)
from pytest_semantic_assert.reporting import AssertionRecord, SemanticReporter
from pytest_semantic_assert.similarity import cosine_similarity


def _resolve_runtime() -> tuple[Configuration, EmbeddingManager, SemanticReporter]:
    """Resolve active plugin configuration, embedding manager, and reporter."""
    try:
        config = pytest.Config.fromdictargs({}, [])
        pytest_config = get_config(config)
        manager = get_embedding_manager(config)
        reporter = get_reporter(config)
    except Exception:
        pytest_config = Configuration()
        manager = EmbeddingManager(pytest_config)
        reporter = SemanticReporter(max_cost_usd=pytest_config.max_cost_usd)
    return pytest_config, manager, reporter


def _resolve_nli() -> tuple[Configuration, NLIBackend, SemanticReporter]:
    """Resolve active plugin configuration, NLI backend, and reporter."""
    try:
        config = pytest.Config.fromdictargs({}, [])
        pytest_config = get_config(config)
        nli_backend = get_nli_backend(config)
        reporter = get_reporter(config)
    except Exception:
        from pytest_semantic_assert.backends.nli import CrossEncoderNLIBackend
        from pytest_semantic_assert.cache import VerdictCache

        pytest_config = Configuration()
        vcache = VerdictCache(
            cache_dir=pytest_config.cache_dir,
            enabled=pytest_config.cache_enabled,
            refresh=pytest_config.refresh_cache,
        )
        nli_backend = CrossEncoderNLIBackend(model_name=pytest_config.nli_model, cache=vcache)
        reporter = SemanticReporter(max_cost_usd=pytest_config.max_cost_usd)
    return pytest_config, nli_backend, reporter


def _validate_threshold(threshold: float, config: Configuration) -> None:
    """Validate threshold range and optional CI threshold floor."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0.0 and 1.0, got: {threshold}")
    if config.min_threshold is not None and threshold < config.min_threshold:
        raise ThresholdFloorError(requested=threshold, floor=config.min_threshold)


def assert_semantically_similar(
    actual: str,
    expected: str,
    threshold: Optional[float] = None,
) -> None:
    """Assert that two texts are semantically similar above a threshold.

    Compares `actual` and `expected` using semantic embeddings and cosine
    similarity. Raises AssertionError if similarity score is below threshold.

    Args:
        actual: The actual text output to test (from LLM, function, etc.)
        expected: The expected text for semantic comparison
        threshold: Similarity threshold (0.0-1.0). If None, uses configured
            default from pytest.ini (default: 0.85)

    Raises:
        AssertionError: If similarity score < threshold, with detailed message
            showing expected, actual, score, and diagnostic suggestion
        ValueError: If actual or expected is empty or outside length bounds
            (3 to max_length characters)
        RuntimeError: If embedding model fails to load after retries
    """
    pytest_config, manager, reporter = _resolve_runtime()
    _run_assert_similar(
        actual=actual,
        expected=expected,
        threshold=threshold,
        config=pytest_config,
        manager=manager,
        reporter=reporter,
        test_id="<standalone>",
    )


def _run_assert_similar(
    actual: str,
    expected: str,
    threshold: Optional[float],
    config: Configuration,
    manager: EmbeddingManager,
    reporter: SemanticReporter,
    test_id: str,
    check_contradiction: bool = False,
    nli_backend: Optional[NLIBackend] = None,
    max_contradiction: float = 0.50,
) -> float:
    """Internal implementation of semantic similarity assertion with telemetry."""
    start = time.perf_counter()
    resolved_threshold = config.threshold if threshold is None else threshold
    _validate_threshold(resolved_threshold, config)

    # Chunk long texts to avoid silent model token-window truncation
    actual_long = exceeds_token_window(actual)
    expected_long = exceeds_token_window(expected)

    if actual_long or expected_long:
        actual_chunks, hits_a = manager.get_chunk_embeddings(actual)
        expected_chunks, hits_e = manager.get_chunk_embeddings(expected)
        # Mean-pool chunk embeddings for full-document comparison
        import numpy as np

        actual_embedding = np.mean([vec for _, vec in actual_chunks], axis=0).astype(np.float32)
        expected_embedding = np.mean([vec for _, vec in expected_chunks], axis=0).astype(np.float32)
        cache_hit = hits_a == len(actual_chunks) and hits_e == len(expected_chunks)
    else:
        actual_embedding, hit_a = manager.get_embedding_with_meta(actual)
        expected_embedding, hit_e = manager.get_embedding_with_meta(expected)
        cache_hit = hit_a and hit_e

    score = cosine_similarity(actual_embedding, expected_embedding)
    passed = score >= resolved_threshold
    details: dict[str, object] = {
        "chunked": actual_long or expected_long,
    }

    # Optional local NLI contradiction guard (catches negation blindness)
    contradiction_score: Optional[float] = None
    if passed and check_contradiction and nli_backend is not None:
        nli_res = nli_backend.predict(actual, expected)
        contradiction_score = nli_res.contradiction
        details["nli_contradiction"] = round(nli_res.contradiction, 4)
        details["nli_entailment"] = round(nli_res.entailment, 4)
        if nli_res.contradiction >= max_contradiction:
            passed = False

    latency_ms = (time.perf_counter() - start) * 1000.0
    reporter.record(
        AssertionRecord(
            test_id=test_id,
            assertion_type="assert_semantically_similar",
            tier="local_nli" if contradiction_score is not None else "local_embedding",
            passed=passed,
            score=score,
            threshold=resolved_threshold,
            model=manager.active_model_name,
            latency_ms=latency_ms,
            cache_hit=cache_hit,
            details=details,
        )
    )

    if not passed:
        if contradiction_score is not None and contradiction_score >= max_contradiction:
            raise AssertionError(
                f"Semantic contradiction detected despite high embedding similarity\n\n"
                f'Expected (semantically): "{expected}"\n'
                f'Actual: "{actual}"\n'
                f"Similarity Score: {score:.2f} (threshold: {resolved_threshold})\n"
                f"NLI Contradiction Probability: {contradiction_score:.2f} "
                f"(max allowed: {max_contradiction})\n\n"
                f"Suggestion: The texts share vocabulary but express contradictory meanings "
                f"(e.g. negation or opposite outcomes). Review actual output for factual reversal."
            )
        message = _format_error_message(actual, expected, score, resolved_threshold)
        raise AssertionError(message)

    return score


def assert_semantically_similar_to_any(
    actual: str,
    expected_list: list[str],
    threshold: Optional[float] = None,
) -> None:
    """Assert that text is semantically similar to ANY option in a list.

    Compares `actual` against each item in `expected_list` using semantic
    similarity. Passes if ANY comparison meets threshold. Uses batch embedding
    for uncached candidates.

    Args:
        actual: The actual text output to test
        expected_list: List of acceptable expected texts (non-empty)
        threshold: Similarity threshold (0.0-1.0). If None, uses configured
            default from pytest.ini (default: 0.85)

    Raises:
        AssertionError: If ALL comparisons fail threshold, with detailed message
            showing all similarity scores
        ValueError: If actual is invalid, expected_list is empty, or any item
            is outside length bounds
        RuntimeError: If embedding model fails to load after retries
    """
    if not expected_list:
        raise ValueError("expected_list must be non-empty")

    pytest_config, manager, reporter = _resolve_runtime()
    _run_assert_similar_to_any(
        actual=actual,
        expected_list=expected_list,
        threshold=threshold,
        config=pytest_config,
        manager=manager,
        reporter=reporter,
        test_id="<standalone>",
    )


def _run_assert_similar_to_any(
    actual: str,
    expected_list: list[str],
    threshold: Optional[float],
    config: Configuration,
    manager: EmbeddingManager,
    reporter: SemanticReporter,
    test_id: str,
) -> float:
    """Internal implementation of multi-option similarity assertion using batch encoding."""
    if not expected_list:
        raise ValueError("expected_list must be non-empty")

    start = time.perf_counter()
    resolved_threshold = config.threshold if threshold is None else threshold
    _validate_threshold(resolved_threshold, config)

    actual_embedding, hit_a = manager.get_embedding_with_meta(actual)
    expected_embeddings, hits_e = manager.get_embeddings_batch(expected_list)

    scores: list[tuple[str, float]] = []
    best_score = 0.0
    passed = False

    for expected, expected_embedding in zip(expected_list, expected_embeddings):
        score = cosine_similarity(actual_embedding, expected_embedding)
        scores.append((expected, score))
        if score > best_score:
            best_score = score
        if score >= resolved_threshold:
            passed = True

    latency_ms = (time.perf_counter() - start) * 1000.0
    reporter.record(
        AssertionRecord(
            test_id=test_id,
            assertion_type="assert_semantically_similar_to_any",
            tier="local_embedding",
            passed=passed,
            score=best_score,
            threshold=resolved_threshold,
            model=manager.active_model_name,
            latency_ms=latency_ms,
            cache_hit=hit_a and hits_e == len(expected_list),
            details={"candidates": len(expected_list)},
        )
    )

    if passed:
        return best_score

    message = _format_multi_error_message(actual, scores, resolved_threshold)
    raise AssertionError(message)


def assert_semantically_contains(
    actual: str,
    expected: str,
    threshold: Optional[float] = None,
) -> None:
    """Assert that a (potentially long) text semantically contains an expected passage/fact.

    Splits `actual` into overlapping sentence-aware chunks so long agent outputs
    are never silently truncated past the embedding model's token window, and
    passes if any chunk reaches `threshold` similarity with `expected`.

    Args:
        actual: Long text or agent output to search.
        expected: Expected claim, fact, or passage.
        threshold: Similarity threshold (0.0-1.0). Defaults to configured threshold.
    """
    pytest_config, manager, reporter = _resolve_runtime()
    _run_assert_contains(
        actual=actual,
        expected=expected,
        threshold=threshold,
        config=pytest_config,
        manager=manager,
        reporter=reporter,
        test_id="<standalone>",
    )


def _run_assert_contains(
    actual: str,
    expected: str,
    threshold: Optional[float],
    config: Configuration,
    manager: EmbeddingManager,
    reporter: SemanticReporter,
    test_id: str,
) -> float:
    """Internal chunked passage-level containment assertion."""
    start = time.perf_counter()
    resolved_threshold = config.threshold if threshold is None else threshold
    _validate_threshold(resolved_threshold, config)

    expected_embedding, hit_e = manager.get_embedding_with_meta(expected)
    chunk_pairs, hits_c = manager.get_chunk_embeddings(actual)

    best_chunk = ""
    best_score = 0.0
    for chunk_str, chunk_vec in chunk_pairs:
        score = cosine_similarity(chunk_vec, expected_embedding)
        if score >= best_score:
            best_score = score
            best_chunk = chunk_str

    passed = best_score >= resolved_threshold
    latency_ms = (time.perf_counter() - start) * 1000.0
    reporter.record(
        AssertionRecord(
            test_id=test_id,
            assertion_type="assert_semantically_contains",
            tier="local_embedding",
            passed=passed,
            score=best_score,
            threshold=resolved_threshold,
            model=manager.active_model_name,
            latency_ms=latency_ms,
            cache_hit=hit_e and hits_c == len(chunk_pairs),
            details={"num_chunks": len(chunk_pairs)},
        )
    )

    if passed:
        return best_score

    raise AssertionError(
        f"Expected semantic content not found in any passage\n\n"
        f'Expected (semantically contained): "{expected}"\n'
        f'Closest Passage ({len(chunk_pairs)} chunks scanned): "{best_chunk}"\n'
        f"Best Chunk Similarity Score: {best_score:.2f} (threshold: {resolved_threshold})\n\n"
        f"Suggestion: {_suggest_action(best_score, resolved_threshold)}"
    )


def assert_semantically_different(
    actual: str,
    forbidden: str,
    max_similarity: float = 0.70,
) -> None:
    """Assert that `actual` is semantically distinct from `forbidden` text.

    Args:
        actual: Actual output text.
        forbidden: Text/topic that `actual` must NOT resemble.
        max_similarity: Maximum allowed cosine similarity (must be strictly below).
    """
    pytest_config, manager, reporter = _resolve_runtime()
    _run_assert_different(
        actual=actual,
        forbidden=forbidden,
        max_similarity=max_similarity,
        config=pytest_config,
        manager=manager,
        reporter=reporter,
        test_id="<standalone>",
    )


def _run_assert_different(
    actual: str,
    forbidden: str,
    max_similarity: float,
    config: Configuration,
    manager: EmbeddingManager,
    reporter: SemanticReporter,
    test_id: str,
) -> float:
    """Internal negative semantic similarity check."""
    start = time.perf_counter()
    if not 0.0 <= max_similarity <= 1.0:
        raise ValueError(f"max_similarity must be between 0.0 and 1.0, got: {max_similarity}")

    actual_embedding, hit_a = manager.get_embedding_with_meta(actual)
    forbidden_embedding, hit_f = manager.get_embedding_with_meta(forbidden)
    score = cosine_similarity(actual_embedding, forbidden_embedding)
    passed = score < max_similarity

    latency_ms = (time.perf_counter() - start) * 1000.0
    reporter.record(
        AssertionRecord(
            test_id=test_id,
            assertion_type="assert_semantically_different",
            tier="local_embedding",
            passed=passed,
            score=score,
            threshold=max_similarity,
            model=manager.active_model_name,
            latency_ms=latency_ms,
            cache_hit=hit_a and hit_f,
        )
    )

    if passed:
        return score

    raise AssertionError(
        f"Texts are too semantically similar (expected distinct meanings)\n\n"
        f'Forbidden (semantically): "{forbidden}"\n'
        f'Actual: "{actual}"\n'
        f"Similarity Score: {score:.2f} (max allowed: < {max_similarity})\n\n"
        f"Suggestion: The actual output closely matches forbidden semantic content. "
        f"Inspect the generated text for policy, safety, or refusal regressions."
    )


def assert_entails(
    premise: str,
    hypothesis: str,
    threshold: float = 0.70,
) -> None:
    """Assert via local NLI that `premise` logically entails `hypothesis`.

    Unlike cosine similarity, NLI distinguishes negation and directionality:
    "Your refund was denied" does NOT entail "Your refund was approved".

    Args:
        premise: The actual text/output produced by the LLM or agent.
        hypothesis: The required claim that must follow from `premise`.
        threshold: Minimum entailment probability (0.0-1.0, default 0.70).
    """
    pytest_config, nli_backend, reporter = _resolve_nli()
    _run_assert_entails(
        premise=premise,
        hypothesis=hypothesis,
        threshold=threshold,
        config=pytest_config,
        nli_backend=nli_backend,
        reporter=reporter,
        test_id="<standalone>",
    )


def _run_assert_entails(
    premise: str,
    hypothesis: str,
    threshold: float,
    config: Configuration,
    nli_backend: NLIBackend,
    reporter: SemanticReporter,
    test_id: str,
) -> float:
    """Internal NLI entailment assertion."""
    start = time.perf_counter()
    _validate_threshold(threshold, config)

    if len(premise.strip()) < 3 or len(hypothesis.strip()) < 3:
        raise ValueError("premise and hypothesis must be at least 3 characters long")

    scores = nli_backend.predict(premise, hypothesis)
    passed = scores.entailment >= threshold
    latency_ms = (time.perf_counter() - start) * 1000.0

    reporter.record(
        AssertionRecord(
            test_id=test_id,
            assertion_type="assert_entails",
            tier="local_nli",
            passed=passed,
            score=scores.entailment,
            threshold=threshold,
            model=scores.model or nli_backend.model_name,
            latency_ms=latency_ms,
            cache_hit=scores.cache_hit,
            details={
                "entailment": round(scores.entailment, 4),
                "neutral": round(scores.neutral, 4),
                "contradiction": round(scores.contradiction, 4),
            },
        )
    )

    if passed:
        return scores.entailment

    raise AssertionError(
        f"NLI entailment check failed\n\n"
        f'Premise (actual): "{premise}"\n'
        f'Required Hypothesis: "{hypothesis}"\n'
        f"NLI Probabilities: entailment={scores.entailment:.2f} (threshold: {threshold}), "
        f"neutral={scores.neutral:.2f}, contradiction={scores.contradiction:.2f}\n\n"
        f"Suggestion: The actual output does not logically entail the required claim. "
        f"Check for missing facts, ambiguity, or negation."
    )


def assert_not_contradicts(
    actual: str,
    reference: str,
    max_contradiction: float = 0.50,
) -> None:
    """Assert via local NLI that `actual` does NOT contradict `reference`.

    Args:
        actual: Actual output text.
        reference: Policy, ground truth, or factual context that must not be contradicted.
        max_contradiction: Maximum allowed contradiction probability (must stay strictly below).
    """
    pytest_config, nli_backend, reporter = _resolve_nli()
    _run_assert_not_contradicts(
        actual=actual,
        reference=reference,
        max_contradiction=max_contradiction,
        config=pytest_config,
        nli_backend=nli_backend,
        reporter=reporter,
        test_id="<standalone>",
    )


def _run_assert_not_contradicts(
    actual: str,
    reference: str,
    max_contradiction: float,
    config: Configuration,
    nli_backend: NLIBackend,
    reporter: SemanticReporter,
    test_id: str,
) -> float:
    """Internal NLI non-contradiction assertion."""
    start = time.perf_counter()
    if not 0.0 <= max_contradiction <= 1.0:
        raise ValueError(
            f"max_contradiction must be between 0.0 and 1.0, got: {max_contradiction}"
        )
    if len(actual.strip()) < 3 or len(reference.strip()) < 3:
        raise ValueError("actual and reference must be at least 3 characters long")

    scores = nli_backend.predict(reference, actual)
    passed = scores.contradiction < max_contradiction
    latency_ms = (time.perf_counter() - start) * 1000.0

    reporter.record(
        AssertionRecord(
            test_id=test_id,
            assertion_type="assert_not_contradicts",
            tier="local_nli",
            passed=passed,
            score=1.0 - scores.contradiction,
            threshold=1.0 - max_contradiction,
            model=scores.model or nli_backend.model_name,
            latency_ms=latency_ms,
            cache_hit=scores.cache_hit,
            details={
                "entailment": round(scores.entailment, 4),
                "neutral": round(scores.neutral, 4),
                "contradiction": round(scores.contradiction, 4),
            },
        )
    )

    if passed:
        return scores.contradiction

    raise AssertionError(
        f"NLI contradiction detected\n\n"
        f'Reference: "{reference}"\n'
        f'Actual: "{actual}"\n'
        f"NLI Probabilities: contradiction={scores.contradiction:.2f} "
        f"(max allowed: < {max_contradiction}), "
        f"entailment={scores.entailment:.2f}, neutral={scores.neutral:.2f}\n\n"
        f"Suggestion: The actual output contradicts the reference statement. "
        f"Inspect the model response for factual or policy reversals."
    )


def _format_error_message(actual: str, expected: str, score: float, threshold: float) -> str:
    """Format detailed assertion error message."""
    suggestion = _suggest_action(score, threshold)

    return (
        f"Semantic similarity too low\n\n"
        f'Expected (semantically): "{expected}"\n'
        f'Actual: "{actual}"\n'
        f"Similarity Score: {score:.2f} (threshold: {threshold})\n\n"
        f"Suggestion: {suggestion}"
    )


def _format_multi_error_message(
    actual: str, scores: list[tuple[str, float]], threshold: float
) -> str:
    """Format error message for multi-value assertion."""
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores_text = "\n".join(f'  - "{expected}": {score:.2f}' for expected, score in sorted_scores)
    best_score = sorted_scores[0][1] if sorted_scores else 0.0
    suggestion = _suggest_action(best_score, threshold)

    return (
        f"Semantic similarity too low for all options\n\n"
        f'Actual: "{actual}"\n'
        f"Similarity Scores (threshold: {threshold}):\n"
        f"{scores_text}\n\n"
        f"Suggestion: {suggestion}"
    )


def _suggest_action(score: float, threshold: float) -> str:
    """Generate objective, anti-reward-hacking diagnostic suggestion."""
    if score < 0.3:
        return (
            "These texts are semantically unrelated (similarity < 0.3). "
            "Inspect why the actual output diverged from the expected meaning."
        )
    elif score < 0.6:
        return (
            "These texts are somewhat related but differ in meaning (similarity 0.3-0.6). "
            "Inspect which core concepts or facts are missing from the actual output."
        )
    else:
        return (
            f"Texts are nearly similar (score {score:.2f} vs threshold {threshold}). "
            f"Inspect the semantic delta between actual and expected outputs for missing "
            f"details, qualifiers, or phrasing drift."
        )
