"""Async semantic assertion functions for async test contexts.

This module provides async wrappers around synchronous semantic assertions,
allowing seamless integration with pytest-asyncio and async LLM testing workflows.

The async functions run synchronous assertion logic in a thread pool to avoid
blocking the event loop, enabling natural async/await syntax in tests.
"""

import asyncio
from typing import Optional

from pytest_semantic_assert.assertions import (
    assert_entails as _sync_assert_entails,
)
from pytest_semantic_assert.assertions import (
    assert_not_contradicts as _sync_assert_not_contradicts,
)
from pytest_semantic_assert.assertions import (
    assert_semantically_contains as _sync_assert_semantically_contains,
)
from pytest_semantic_assert.assertions import (
    assert_semantically_different as _sync_assert_semantically_different,
)
from pytest_semantic_assert.assertions import (
    assert_semantically_similar as _sync_assert_semantically_similar,
)
from pytest_semantic_assert.assertions import (
    assert_semantically_similar_to_any as _sync_assert_semantically_similar_to_any,
)


async def assert_semantically_similar_async(
    actual: str,
    expected: str,
    threshold: Optional[float] = None,
) -> None:
    """Async version of assert_semantically_similar."""
    await asyncio.to_thread(
        _sync_assert_semantically_similar,
        actual,
        expected,
        threshold,
    )


async def assert_semantically_similar_to_any_async(
    actual: str,
    expected_list: list[str],
    threshold: Optional[float] = None,
) -> None:
    """Async version of assert_semantically_similar_to_any."""
    await asyncio.to_thread(
        _sync_assert_semantically_similar_to_any,
        actual,
        expected_list,
        threshold,
    )


async def assert_semantically_contains_async(
    actual: str,
    expected: str,
    threshold: Optional[float] = None,
) -> None:
    """Async version of assert_semantically_contains."""
    await asyncio.to_thread(
        _sync_assert_semantically_contains,
        actual,
        expected,
        threshold,
    )


async def assert_semantically_different_async(
    actual: str,
    forbidden: str,
    max_similarity: float = 0.70,
) -> None:
    """Async version of assert_semantically_different."""
    await asyncio.to_thread(
        _sync_assert_semantically_different,
        actual,
        forbidden,
        max_similarity,
    )


async def assert_entails_async(
    premise: str,
    hypothesis: str,
    threshold: float = 0.70,
) -> None:
    """Async version of assert_entails."""
    await asyncio.to_thread(
        _sync_assert_entails,
        premise,
        hypothesis,
        threshold,
    )


async def assert_not_contradicts_async(
    actual: str,
    reference: str,
    max_contradiction: float = 0.50,
) -> None:
    """Async version of assert_not_contradicts."""
    await asyncio.to_thread(
        _sync_assert_not_contradicts,
        actual,
        reference,
        max_contradiction,
    )
